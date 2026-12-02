/*
 * Copyright 2026 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef CPL_SERV_H_INCLUDED
#define CPL_SERV_H_INCLUDED

#include "geo_config.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef GEOTIFF_HAVE_STRINGS_H
#include <strings.h>
#endif

#ifndef GTIF_DLL
#define GTIF_DLL
#endif

#ifdef __cplusplus
#define CPL_C_START extern "C" {
#define CPL_C_END }
#else
#define CPL_C_START
#define CPL_C_END
#endif

CPL_C_START

#ifndef FALSE
#define FALSE 0
#endif

#ifndef TRUE
#define TRUE 1
#endif

#ifndef MIN
#define MIN(a, b) (((a) < (b)) ? (a) : (b))
#endif

#ifndef MAX
#define MAX(a, b) (((a) > (b)) ? (a) : (b))
#endif

#ifndef ABS
#define ABS(x) (((x) < 0) ? (-1 * (x)) : (x))
#endif

#ifndef EQUAL
#if defined(_WIN32) && !defined(__CYGWIN__)
#if (_MSC_FULL_VER >= 15000000)
#define EQUALN(a, b, n) (_strnicmp(a, b, n) == 0)
#define EQUAL(a, b) (_stricmp(a, b) == 0)
#else
#define EQUALN(a, b, n) (strnicmp(a, b, n) == 0)
#define EQUAL(a, b) (stricmp(a, b) == 0)
#endif
#else
#define EQUALN(a, b, n) (strncasecmp(a, b, n) == 0)
#define EQUAL(a, b) (strcasecmp(a, b) == 0)
#endif
#endif

/* Memory management helpers mapped to LibGeoTIFF CPL symbols. */
#define CPLMalloc gtCPLMalloc
#define CPLCalloc gtCPLCalloc
#define CPLRealloc gtCPLRealloc
#define CPLStrdup gtCPLStrdup

extern void GTIF_DLL *gtCPLMalloc(int);
extern void GTIF_DLL *gtCPLCalloc(int, int);
extern void GTIF_DLL *gtCPLRealloc(void *, int);
extern char GTIF_DLL *gtCPLStrdup(const char *);

#define CPLFree(x)                                                             \
    {                                                                          \
        if ((x) != NULL)                                                       \
            VSIFree(x);                                                        \
    }

/* Virtual file and allocator shims backed by stdio and _GTIF allocators. */
#define VSIFOpen fopen
#define VSIFClose fclose
#define VSIFSeek fseek
#define VSIFTell ftell
#define VSIRewind rewind
#define VSIFRead fread
#define VSIFGets fgets
#define VSIFPuts fputs
#define VSIFPutc fputc
#define VSIFPrintf fprintf
#define VSIFEof feof

#define VSICalloc(x, y) _GTIFcalloc((x) * (y))
#define VSIMalloc _GTIFcalloc
#define VSIRealloc _GTIFrealloc
#define VSIFree _GTIFFree

/* Locale-independent floating-point parsing. */
#if !defined(GTIFAtof)
#define GTIFAtof atof
#endif
extern double GTIF_DLL GTIFStrtod(const char *nptr, char **endptr);

/* Line reader helper. */
#define CPLReadLine gtCPLReadLine
extern const char GTIF_DLL *gtCPLReadLine(FILE *);

/* Error severity classification and diagnostic codes. */
typedef enum
{
    CE_None = 0,
    CE_Log = 1,
    CE_Warning = 2,
    CE_Failure = 3,
    CE_Fatal = 4
} CPLErr;

#define CPLE_AppDefined 1
#define CPLE_OutOfMemory 2
#define CPLE_FileIO 3
#define CPLE_OpenFailed 4
#define CPLE_IllegalArg 5
#define CPLE_NotSupported 6
#define CPLE_AssertionFailed 7
#define CPLE_NoWriteAccess 8

#define CPLError gtCPLError
#define CPLErrorReset gtCPLErrorReset
#define CPLGetLastErrorNo gtCPLGetLastErrorNo
#define CPLGetLastErrorMsg gtCPLGetLastErrorMsg
#define CPLSetErrorHandler gtCPLSetErrorHandler
#define _CPLAssert gt_CPLAssert

extern void GTIF_DLL gtCPLError(CPLErr eErrClass, int err_no,
                                const char *fmt, ...);
extern void GTIF_DLL gtCPLErrorReset(void);
extern int GTIF_DLL gtCPLGetLastErrorNo(void);
extern const char GTIF_DLL *gtCPLGetLastErrorMsg(void);
extern void GTIF_DLL gtCPLSetErrorHandler(void (*pfnErrorHandler)(CPLErr, int,
                                                                  const char *));
extern void GTIF_DLL gt_CPLAssert(const char *, const char *, int);

#ifdef DEBUG
#define CPLAssert(expr)                                                        \
    ((expr) ? (void)(0) : _CPLAssert(#expr, __FILE__, __LINE__))
#else
#define CPLAssert(expr)
#endif

/* String-list (CSL) manipulation API. */
#define CSLAddString gtCSLAddString
#define CSLCount gtCSLCount
#define CSLGetField gtCSLGetField
#define CSLDestroy gtCSLDestroy
#define CSLDuplicate gtCSLDuplicate
#define CSLTokenizeString gtCSLTokenizeString
#define CSLTokenizeStringComplex gtCSLTokenizeStringComplex

extern char GTIF_DLL **gtCSLAddString(char **papszStrList,
                                      const char *pszNewString);
extern int GTIF_DLL gtCSLCount(char **papszStrList);
extern const char GTIF_DLL *gtCSLGetField(char **, int);
extern void GTIF_DLL gtCSLDestroy(char **papszStrList);
extern char GTIF_DLL **gtCSLDuplicate(char **papszStrList);
extern char GTIF_DLL **gtCSLTokenizeString(const char *pszString);
extern char GTIF_DLL **gtCSLTokenizeStringComplex(const char *pszString,
                                                  const char *pszDelimiter,
                                                  int bHonourStrings,
                                                  int bAllowEmptyTokens);

/* CSV lookup filename hook. */
#define SetCSVFilenameHook gtSetCSVFilenameHook
extern void GTIF_DLL
gtSetCSVFilenameHook(const char *(*CSVFileOverride)(const char *));

CPL_C_END

#endif /* CPL_SERV_H_INCLUDED */
