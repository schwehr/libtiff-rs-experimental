/*
 * Copyright 2026 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

#include "geo_config.h"
#include "cpl_serv.h"
#include "geotiffio.h"
#include "xtiffio.h"
#include "geo_tiffp.h"
#include "geo_keyp.h"
#include "geo_simpletags.h"
#include "geo_normalize.h"
#include "geonames.h"

_Static_assert(LIBGEOTIFF_MAJOR_VERSION == 1, "major 1");
_Static_assert(LIBGEOTIFF_MINOR_VERSION == 7, "minor 7");
_Static_assert(LIBGEOTIFF_PATCH_VERSION == 4, "patch 4");
_Static_assert(LIBGEOTIFF_VERSION == 1740, "version 1740");
_Static_assert(GvCurrentVersion == 1, "GvCurrentVersion 1");
_Static_assert(GEOTIFF_SPEC_1_0_VERSION == 1, "spec 1.0 ver");
_Static_assert(GEOTIFF_SPEC_1_0_KEY_REVISION == 1, "spec 1.0 keyrev");
_Static_assert(GEOTIFF_SPEC_1_0_MINOR_REVISION == 0, "spec 1.0 minrev");
_Static_assert(GEOTIFF_SPEC_1_1_VERSION == 1, "spec 1.1 ver");
_Static_assert(GEOTIFF_SPEC_1_1_KEY_REVISION == 1, "spec 1.1 keyrev");
_Static_assert(GEOTIFF_SPEC_1_1_MINOR_REVISION == 1, "spec 1.1 minrev");
_Static_assert(sizeof(KeyEntry) == 8, "KeyEntry 8 bytes");
_Static_assert(sizeof(KeyHeader) == 8, "KeyHeader 8 bytes");
_Static_assert(coordtrans_end == 28, "coordtrans_end 28");

#ifdef HAVE_TIFFClientOpenExt
typedef int have_client_open_ext_ok;
#else
#error "HAVE_TIFFClientOpenExt must be defined"
#endif

void verify_all_c11_declarations(void);

void verify_all_c11_declarations(void) {
#define CHK(sig, fn)                                                           \
    do {                                                                       \
        int ok_ = _Generic((fn), sig: 1);                                      \
        (void)ok_;                                                             \
    } while (0)

    /* cpl_serv.h */
    CHK(void *(*)(int), gtCPLMalloc);
    CHK(void *(*)(int, int), gtCPLCalloc);
    CHK(void *(*)(void *, int), gtCPLRealloc);
    CHK(char *(*)(const char *), gtCPLStrdup);
    CHK(double (*)(const char *, char **), GTIFStrtod);
    CHK(const char *(*)(FILE *), gtCPLReadLine);
    CHK(const char *(*)(FILE *), CPLReadLine);
    CHK(void (*)(CPLErr, int, const char *, ...), gtCPLError);
    CHK(void (*)(void), gtCPLErrorReset);
    CHK(int (*)(void), gtCPLGetLastErrorNo);
    CHK(const char *(*)(void), gtCPLGetLastErrorMsg);
    CHK(void (*)(void (*)(CPLErr, int, const char *)), gtCPLSetErrorHandler);
    CHK(void (*)(const char *, const char *, int), gt_CPLAssert);
    CHK(char **(*)(char **, const char *), gtCSLAddString);
    CHK(int (*)(char **), gtCSLCount);
    CHK(const char *(*)(char **, int), gtCSLGetField);
    CHK(void (*)(char **), gtCSLDestroy);
    CHK(char **(*)(char **), gtCSLDuplicate);
    CHK(char **(*)(const char *), gtCSLTokenizeString);
    CHK(char **(*)(const char *, const char *, int, int),
        gtCSLTokenizeStringComplex);
    CHK(void (*)(const char *(*)(const char *)), gtSetCSVFilenameHook);

    /* geotiff.h */
    CHK(GTIF *(*)(void *), GTIFNew);
    CHK(GTIF *(*)(void *, GTErrorCallback, void *), GTIFNewEx);
    CHK(GTIF *(*)(void *), GTIFNewSimpleTags);
    CHK(GTIF *(*)(void *, TIFFMethod *), GTIFNewWithMethods);
    CHK(GTIF *(*)(void *, TIFFMethod *, GTErrorCallback, void *),
        GTIFNewWithMethodsEx);
    CHK(void (*)(GTIF *), GTIFFree);
    CHK(int (*)(GTIF *), GTIFWriteKeys);
    CHK(void (*)(GTIF *, int *, int *), GTIFDirectoryInfo);
    CHK(void *(*)(GTIF *), GTIFGetUserData);
    CHK(int (*)(GTIF *, unsigned short, unsigned short, unsigned short),
        GTIFSetVersionNumbers);
    CHK(int (*)(GTIF *, geokey_t, int *, tagtype_t *), GTIFKeyInfo);
    CHK(int (*)(GTIF *, geokey_t, void *, int, int), GTIFKeyGet);
    CHK(int (*)(GTIF *, geokey_t, char *, int), GTIFKeyGetASCII);
    CHK(int (*)(GTIF *, geokey_t, unsigned short *, int, int), GTIFKeyGetSHORT);
    CHK(int (*)(GTIF *, geokey_t, double *, int, int), GTIFKeyGetDOUBLE);
    CHK(int (*)(GTIF *, geokey_t, tagtype_t, int, ...), GTIFKeySet);
    CHK(void (*)(GTIF *, GTIFPrintMethod, void *), GTIFPrint);
    CHK(int (*)(GTIF *, GTIFReadMethod, void *), GTIFImport);
    CHK(char *(*)(geokey_t), GTIFKeyName);
    CHK(const char *(*)(GTIF *, geokey_t), GTIFKeyNameEx);
    CHK(char *(*)(geokey_t, int), GTIFValueName);
    CHK(const char *(*)(GTIF *, geokey_t, int), GTIFValueNameEx);
    CHK(char *(*)(tagtype_t), GTIFTypeName);
    CHK(char *(*)(int), GTIFTagName);
    CHK(int (*)(const char *), GTIFKeyCode);
    CHK(int (*)(geokey_t, const char *), GTIFValueCode);
    CHK(int (*)(const char *), GTIFTypeCode);
    CHK(int (*)(const char *), GTIFTagCode);
    CHK(int (*)(GTIF *, double *, double *), GTIFImageToPCS);
    CHK(int (*)(GTIF *, double *, double *), GTIFPCSToImage);

    /* xtiffio.h */
    CHK(void (*)(void), XTIFFInitialize);
    CHK(TIFF *(*)(const char *, const char *), XTIFFOpen);
    CHK(TIFF *(*)(int, const char *, const char *), XTIFFFdOpen);
    CHK(void (*)(TIFF *), XTIFFClose);
    CHK(TIFF *(*)(const char *, const char *, thandle_t, TIFFReadWriteProc,
                  TIFFReadWriteProc, TIFFSeekProc, TIFFCloseProc, TIFFSizeProc,
                  TIFFMapFileProc, TIFFUnmapFileProc),
        XTIFFClientOpen);
    CHK(TIFF *(*)(const char *, const char *, TIFFOpenOptions *), XTIFFOpenExt);
    CHK(TIFF *(*)(int, const char *, const char *, TIFFOpenOptions *),
        XTIFFFdOpenExt);
    CHK(TIFF *(*)(const char *, const char *, thandle_t, TIFFReadWriteProc,
                  TIFFReadWriteProc, TIFFSeekProc, TIFFCloseProc, TIFFSizeProc,
                  TIFFMapFileProc, TIFFUnmapFileProc, TIFFOpenOptions *),
        XTIFFClientOpenExt);

    /* geo_tiffp.h */
    CHK(gsize_t *, _gtiff_size);
    CHK(void (*)(TIFFMethod *), _GTIFSetDefaultTIFF);
    CHK(gdata_t (*)(gsize_t), _GTIFcalloc);
    CHK(gdata_t (*)(gdata_t, gsize_t), _GTIFrealloc);
    CHK(void (*)(gdata_t), _GTIFFree);
    CHK(void (*)(gdata_t, gdata_t, gsize_t), _GTIFmemcpy);

    /* geo_simpletags.h */
    CHK(void (*)(TIFFMethod *), GTIFSetSimpleTagsMethods);
    CHK(int (*)(ST_TIFF *, int, int, int, void *), ST_SetKey);
    CHK(int (*)(ST_TIFF *, int, int *, int *, void **), ST_GetKey);
    CHK(ST_TIFF *(*)(void), ST_Create);
    CHK(void (*)(ST_TIFF *), ST_Destroy);
    CHK(int (*)(int), ST_TagType);

    /* geo_normalize.h */
    CHK(int (*)(void *, int, char **, short *, short *, short *),
        GTIFGetPCSInfoEx);
    CHK(int (*)(int, char **, short *, short *, short *), GTIFGetPCSInfo);
    CHK(int (*)(void *, int, char **, short *, double *),
        GTIFGetProjTRFInfoEx);
    CHK(int (*)(int, char **, short *, double *), GTIFGetProjTRFInfo);
    CHK(int (*)(void *, int, char **, short *, short *, short *),
        GTIFGetGCSInfoEx);
    CHK(int (*)(int, char **, short *, short *, short *), GTIFGetGCSInfo);
    CHK(int (*)(void *, int, char **, short *), GTIFGetDatumInfoEx);
    CHK(int (*)(int, char **, short *), GTIFGetDatumInfo);
    CHK(int (*)(void *, int, char **, double *, double *),
        GTIFGetEllipsoidInfoEx);
    CHK(int (*)(int, char **, double *, double *), GTIFGetEllipsoidInfo);
    CHK(int (*)(void *, int, char **, double *), GTIFGetPMInfoEx);
    CHK(int (*)(int, char **, double *), GTIFGetPMInfo);
    CHK(double (*)(const char *, int), GTIFAngleStringToDD);
    CHK(int (*)(void *, int, char **, double *), GTIFGetUOMLengthInfoEx);
    CHK(int (*)(int, char **, double *), GTIFGetUOMLengthInfo);
    CHK(int (*)(void *, int, char **, double *), GTIFGetUOMAngleInfoEx);
    CHK(int (*)(int, char **, double *), GTIFGetUOMAngleInfo);
    CHK(double (*)(double, int), GTIFAngleToDD);
    CHK(void (*)(char *), GTIFFreeMemory);
    CHK(void (*)(GTIF *, void *), GTIFAttachPROJContext);
    CHK(void *(*)(GTIF *, int, int *), GTIFGetPROJContext);
    CHK(int (*)(GTIF *, GTIFDefn *), GTIFGetDefn);
    CHK(void (*)(GTIFDefn *, FILE *), GTIFPrintDefn);
    CHK(void (*)(GTIF *, GTIFDefn *, FILE *), GTIFPrintDefnEx);
    CHK(GTIFDefn *(*)(void), GTIFAllocDefn);
    CHK(void (*)(GTIFDefn *), GTIFFreeDefn);
    CHK(const char *(*)(double, const char *, int), GTIFDecToDMS);
    CHK(int (*)(int, int, int), GTIFMapSysToPCS);
    CHK(int (*)(int, int), GTIFMapSysToProj);
    CHK(int (*)(int, int *, int *), GTIFPCSToMapSys);
    CHK(int (*)(int, int *), GTIFProjToMapSys);
    CHK(char *(*)(GTIFDefn *), GTIFGetProj4Defn);
    CHK(int (*)(GTIFDefn *, int, double *, double *), GTIFProj4ToLatLong);
    CHK(int (*)(GTIFDefn *, int, double *, double *), GTIFProj4FromLatLong);
    CHK(int (*)(GTIF *, const char *), GTIFSetFromProj4);
    CHK(void (*)(void), GTIFDeaccessCSV);

    /* Macro helpers */
    if (0) {
        (void)MIN(1, 2);
        (void)MAX(1, 2);
        (void)ABS(-1);
        (void)EQUAL("a", "A");
        (void)EQUALN("ab", "AC", 1);
        CPLAssert(1 == 1);
        CPLFree((void *)0);
        (void)_keyInfo[0].ki_key;
        (void)_keyInfoV11[0].ki_key;
        (void)_csdefaultValue[0].ki_key;
        (void)_modeltypeValue[0].ki_key;
        (void)_rastertypeValue[0].ki_key;
        (void)_geounitsValue[0].ki_key;
        (void)_geographicValue[0].ki_key;
        (void)_geodeticdatumValue[0].ki_key;
        (void)_ellipsoidValue[0].ki_key;
        (void)_primemeridianValue[0].ki_key;
        (void)_pcstypeValue[0].ki_key;
        (void)_projectionValue[0].ki_key;
        (void)_coordtransValue[0].ki_key;
        (void)_vertcstypeValue[0].ki_key;
        (void)_vdatumValue[0].ki_key;
    }

#undef CHK
}
