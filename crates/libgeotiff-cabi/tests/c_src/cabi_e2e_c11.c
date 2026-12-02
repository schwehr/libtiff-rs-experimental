/*
 * Copyright 2026 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

#define _POSIX_C_SOURCE 200809L

#include <assert.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

#include "geo_config.h"
#include "cpl_serv.h"
#include "geotiff.h"
#include "geotiffio.h"
#include "geo_normalize.h"
#include "geo_simpletags.h"
#include "geo_tiffp.h"
#include "geonames.h"
#include "xtiffio.h"

/* Unused CSV hook callback exercised to test setter registration. */
static const char *test_csv_hook(const char *psz_input) {
    return psz_input;
}

/* Captured CPL error diagnostics. */
static CPLErr g_last_cpl_class = CE_None;
static int g_last_cpl_no = 0;
static char g_last_cpl_msg[512];

static void test_cpl_handler(CPLErr err_class, int err_no, const char *msg) {
    g_last_cpl_class = err_class;
    g_last_cpl_no = err_no;
    snprintf(g_last_cpl_msg, sizeof(g_last_cpl_msg), "%s", msg ? msg : "");
}

/* Captured GTErrorCallback diagnostics. */
static int g_gt_err_count = 0;
static void test_gt_err_callback(GTIF *gtif, int level, const char *fmt, ...) {
    (void)gtif;
    (void)level;
    (void)fmt;
    g_gt_err_count++;
}

/* Custom GTIFPrintMethod / GTIFReadMethod capture. */
struct PrintCapture {
    char buf[8192];
    size_t len;
};

static int capture_print(char *str, void *aux) {
    struct PrintCapture *cap = (struct PrintCapture *)aux;
    size_t slen = strlen(str);
    if (cap->len + slen < sizeof(cap->buf)) {
        memcpy(cap->buf + cap->len, str, slen + 1);
        cap->len += slen;
    }
    return 1;
}

static int stop_print_early(char *str, void *aux) {
    (void)str;
    int *calls = (int *)aux;
    (*calls)++;
    return 0;
}

struct LineFeeder {
    const char *text;
    size_t pos;
};

static int feed_line(char *out, void *aux) {
    struct LineFeeder *f = (struct LineFeeder *)aux;
    if (!f->text[f->pos]) {
        return 0;
    }
    const char *nl = strchr(f->text + f->pos, '\n');
    size_t len = nl ? (size_t)(nl - (f->text + f->pos)) + 1 : strlen(f->text + f->pos);
    if (len > 1000) {
        len = 1000;
    }
    memcpy(out, f->text + f->pos, len);
    out[len] = '\0';
    f->pos += len;
    return 1;
}

/* In-memory XTIFFClientOpen backing buffer. */
struct MemTiffClient {
    unsigned char *data;
    size_t len;
    size_t cap;
    size_t pos;
    int closed;
};

static tmsize_t mem_read(thandle_t h, void *buf, tmsize_t size) {
    struct MemTiffClient *m = (struct MemTiffClient *)h;
    if (size <= 0 || m->pos >= m->len) {
        return 0;
    }
    size_t avail = m->len - m->pos;
    size_t want = (size_t)size < avail ? (size_t)size : avail;
    memcpy(buf, m->data + m->pos, want);
    m->pos += want;
    return (tmsize_t)want;
}

static tmsize_t mem_write(thandle_t h, void *buf, tmsize_t size) {
    struct MemTiffClient *m = (struct MemTiffClient *)h;
    if (size <= 0) {
        return 0;
    }
    size_t need = m->pos + (size_t)size;
    if (need > m->cap) {
        size_t new_cap = m->cap ? m->cap * 2 : 4096;
        while (new_cap < need) {
            new_cap *= 2;
        }
        unsigned char *nb = (unsigned char *)realloc(m->data, new_cap);
        assert(nb != NULL);
        memset(nb + m->cap, 0, new_cap - m->cap);
        m->data = nb;
        m->cap = new_cap;
    }
    memcpy(m->data + m->pos, buf, (size_t)size);
    m->pos += (size_t)size;
    if (m->pos > m->len) {
        m->len = m->pos;
    }
    return size;
}

static toff_t mem_seek(thandle_t h, toff_t off, int whence) {
    struct MemTiffClient *m = (struct MemTiffClient *)h;
    size_t target = 0;
    if (whence == 0) {
        target = (size_t)off;
    } else if (whence == 1) {
        target = m->pos + (size_t)off;
    } else if (whence == 2) {
        target = m->len + (size_t)off;
    }
    m->pos = target;
    return (toff_t)m->pos;
}

static int mem_close(thandle_t h) {
    struct MemTiffClient *m = (struct MemTiffClient *)h;
    m->closed = 1;
    return 0;
}

static toff_t mem_size(thandle_t h) {
    struct MemTiffClient *m = (struct MemTiffClient *)h;
    return (toff_t)m->len;
}

static int mem_map_active(thandle_t h, void **base, toff_t *size) {
    struct MemTiffClient *m = (struct MemTiffClient *)h;
    *base = m->data;
    *size = (toff_t)m->len;
    return 1;
}

static int g_mem_unmap_calls = 0;
static void mem_unmap_track(thandle_t h, void *base, toff_t size) {
    (void)h;
    (void)base;
    (void)size;
    g_mem_unmap_calls++;
}

static int mem_map(thandle_t h, void **base, toff_t *size) {
    (void)h;
    (void)base;
    (void)size;
    return 0;
}

static void mem_unmap(thandle_t h, void *base, toff_t size) {
    (void)h;
    (void)base;
    (void)size;
}

/* Custom TIFFMethod callbacks verified via GTIFNewWithMethodsEx. */
struct CustomBag {
    unsigned short shorts[8];
    int nshorts;
};

static int bag_get(tiff_t *tif, pinfo_t tag, int *count, void *val) {
    struct CustomBag *b = (struct CustomBag *)tif;
    if (tag == 34735 && b->nshorts > 0) {
        size_t bytes = (size_t)b->nshorts * sizeof(unsigned short);
        unsigned short *copy = (unsigned short *)_GTIFcalloc((gsize_t)bytes);
        assert(copy != NULL);
        memcpy(copy, b->shorts, bytes);
        *count = b->nshorts;
        *(void **)val = copy;
        return 1;
    }
    return 0;
}

static int bag_set(tiff_t *tif, pinfo_t tag, int count, void *val) {
    struct CustomBag *b = (struct CustomBag *)tif;
    if (tag == 34735 && count > 0 && count <= 8) {
        memcpy(b->shorts, val, (size_t)count * sizeof(unsigned short));
        b->nshorts = count;
        return 1;
    }
    return 0;
}

static tagtype_t bag_type(tiff_t *tif, pinfo_t tag) {
    (void)tif;
    if (tag == 34735) return TYPE_SHORT;
    if (tag == 34736) return TYPE_DOUBLE;
    if (tag == 34737) return TYPE_ASCII;
    return TYPE_UNKNOWN;
}

static void test_cpl_and_csl(const char *tmp_dir) {
    void *p = gtCPLMalloc(16);
    assert(p != NULL);
    p = gtCPLRealloc(p, 64);
    assert(p != NULL);
    _GTIFFree(p);

    unsigned char *z = (unsigned char *)gtCPLCalloc(4, 8);
    assert(z != NULL && z[0] == 0 && z[31] == 0);
    unsigned char *z2 = (unsigned char *)_GTIFcalloc(16);
    _GTIFmemcpy(z2, "GeoTIFF123456789", 16);
    z2 = (unsigned char *)_GTIFrealloc(z2, 32);
    assert(memcmp(z2, "GeoTIFF123456789", 16) == 0);
    _GTIFFree(z);
    _GTIFFree(z2);

    char *dup = gtCPLStrdup("hello");
    assert(strcmp(dup, "hello") == 0);
    GTIFFreeMemory(dup);
    char *dnull = gtCPLStrdup(NULL);
    assert(strcmp(dnull, "") == 0);
    GTIFFreeMemory(dnull);

    assert(_gtiff_size[TYPE_SHORT] == 2);
    assert(_gtiff_size[TYPE_DOUBLE] == 8);
    assert(_gtiff_size[TYPE_ASCII] == 1);

    char *endp = NULL;
    double dval = GTIFStrtod("  -12.5e2deg", &endp);
    assert(fabs(dval - (-1250.0)) < 1e-12);
    assert(strcmp(endp, "deg") == 0);

    gtCPLSetErrorHandler(test_cpl_handler);
    gtCPLError(CE_Warning, CPLE_IllegalArg, "bad %s=%d val=%.2f", "x", 7, 1.25);
    assert(g_last_cpl_class == CE_Warning);
    assert(g_last_cpl_no == CPLE_IllegalArg);
    assert(strcmp(g_last_cpl_msg, "bad x=7 val=1.25") == 0);
    assert(gtCPLGetLastErrorNo() == CPLE_IllegalArg);
    assert(strcmp(gtCPLGetLastErrorMsg(), "bad x=7 val=1.25") == 0);
    gt_CPLAssert("1 == 0", "cabi_e2e_c11.c", 10);
    assert(g_last_cpl_no == CPLE_AssertionFailed);
    gtCPLErrorReset();
    assert(gtCPLGetLastErrorNo() == 0);
    assert(strcmp(gtCPLGetLastErrorMsg(), "") == 0);
    gtCPLSetErrorHandler(NULL);
    gtCPLError(CE_Warning, CPLE_AppDefined, "default stderr %s", "warn");
    gtCPLErrorReset();

    char line_path[512];
    snprintf(line_path, sizeof(line_path), "%s/lines.txt", tmp_dir);
    FILE *fp = fopen(line_path, "wb");
    assert(fp != NULL);
    fputs("first line\r\nsecond line\n", fp);
    fclose(fp);
    fp = fopen(line_path, "rb");
    assert(fp != NULL);
    assert(strcmp(gtCPLReadLine(fp), "first line") == 0);
    assert(strcmp(CPLReadLine(fp), "second line") == 0);
    assert(gtCPLReadLine(fp) == NULL);
    fclose(fp);
    remove(line_path);

    char **csl = NULL;
    csl = gtCSLAddString(csl, "alpha");
    csl = gtCSLAddString(csl, "beta");
    assert(gtCSLCount(csl) == 2);
    assert(strcmp(gtCSLGetField(csl, 1), "beta") == 0);
    assert(strcmp(gtCSLGetField(csl, 9), "") == 0);
    char **dup_list = gtCSLDuplicate(csl);
    assert(gtCSLCount(dup_list) == 2);
    gtCSLDestroy(dup_list);
    gtCSLDestroy(csl);

    char **toks = gtCSLTokenizeString("one \"two three\"  four\tfive");
    assert(gtCSLCount(toks) == 3);
    assert(strcmp(gtCSLGetField(toks, 1), "two three") == 0);
    assert(strcmp(gtCSLGetField(toks, 2), "four\tfive") == 0);
    gtCSLDestroy(toks);

    char **toks2 = gtCSLTokenizeStringComplex("a,,\"b,c\"", ",", 1, 1);
    assert(gtCSLCount(toks2) == 3);
    assert(strcmp(gtCSLGetField(toks2, 1), "") == 0);
    assert(strcmp(gtCSLGetField(toks2, 2), "b,c") == 0);
    gtCSLDestroy(toks2);

    gtSetCSVFilenameHook(test_csv_hook);
    gtSetCSVFilenameHook(NULL);
}

static void test_simpletags_and_methods(const char *tmp_dir) {
    ST_TIFF *st = ST_Create();
    assert(st != NULL);
    assert(ST_TagType(TIFFTAG_GEOKEYDIRECTORY) == STT_SHORT);
    assert(ST_TagType(TIFFTAG_GEODOUBLEPARAMS) == STT_DOUBLE);
    assert(ST_TagType(TIFFTAG_GEOASCIIPARAMS) == STT_ASCII);

    double scale[3] = {10.0, 10.0, 0.0};
    double tie[6] = {0.0, 0.0, 0.0, 500000.0, 4400000.0, 0.0};
    double matrix[16] = {10.0, 0, 0, 500000.0, 0, -10.0, 0, 4400000.0, 0, 0, 1, 0, 0, 0, 0, 1};
    assert(ST_SetKey(st, TIFFTAG_GEOPIXELSCALE, 3, STT_DOUBLE, scale) == 1);
    assert(ST_SetKey(st, TIFFTAG_GEOTIEPOINTS, 6, STT_DOUBLE, tie) == 1);
    assert(ST_SetKey(st, TIFFTAG_GEOTRANSMATRIX, 16, STT_DOUBLE, matrix) == 1);

    int scount = 0, stype = 0;
    void *sdata = NULL;
    assert(ST_GetKey(st, TIFFTAG_GEOPIXELSCALE, &scount, &stype, &sdata) == 1);
    assert(scount == 3 && stype == STT_DOUBLE && sdata != NULL);

    GTIF *gtif = GTIFNewSimpleTags(st);
    assert(gtif != NULL);
    assert(GTIFSetVersionNumbers(gtif, 1, 1, 0) == 1);
    assert(GTIFKeySet(gtif, GTModelTypeGeoKey, TYPE_SHORT, 1, ModelTypeProjected) == 1);
    assert(GTIFKeySet(gtif, GTRasterTypeGeoKey, TYPE_SHORT, 1, (int)RasterPixelIsArea) == 1);
    assert(GTIFKeySet(gtif, ProjectedCSTypeGeoKey, TYPE_SHORT, 1, 32610) == 1);
    assert(GTIFKeySet(gtif, GTCitationGeoKey, TYPE_ASCII, 0, "UTM 10N Test") == 1);
    double dbl_pair[2] = {1.5, 2.5};
    assert(GTIFKeySet(gtif, GeogSemiMajorAxisGeoKey, TYPE_DOUBLE, 1, 6378137.0) == 1);
    assert(GTIFKeySet(gtif, GeogTOWGS84GeoKey, TYPE_DOUBLE, 2, dbl_pair) == 1);
    assert(GTIFWriteKeys(gtif) == 1);

    int vers[3] = {0}, keycount = 0;
    GTIFDirectoryInfo(gtif, vers, &keycount);
    assert(vers[0] == 1 && vers[1] == 1 && vers[2] == 0);
    assert(keycount >= 5);

    int ksz = 0;
    tagtype_t ktp = TYPE_UNKNOWN;
    assert(GTIFKeyInfo(gtif, ProjectedCSTypeGeoKey, &ksz, &ktp) == 1);
    assert(ksz == 2 && ktp == TYPE_SHORT);

    unsigned short pcs = 0;
    assert(GTIFKeyGetSHORT(gtif, ProjectedCSTypeGeoKey, &pcs, 0, 1) == 1);
    assert(pcs == 32610);
    double smaj = 0.0;
    assert(GTIFKeyGetDOUBLE(gtif, GeogSemiMajorAxisGeoKey, &smaj, 0, 1) == 1);
    assert(fabs(smaj - 6378137.0) < 1e-9);
    char cit[64];
    assert(GTIFKeyGetASCII(gtif, GTCitationGeoKey, cit, (int)sizeof(cit)) == 13);
    assert(strcmp(cit, "UTM 10N Test") == 0);
    unsigned short pcs2 = 0;
    assert(GTIFKeyGet(gtif, ProjectedCSTypeGeoKey, &pcs2, 0, 1) == 1);
    assert(pcs2 == 32610);
    double smaj2 = 0.0;
    assert(GTIFKeyGet(gtif, GeogSemiMajorAxisGeoKey, &smaj2, 0, 1) == 1);
    assert(fabs(smaj2 - 6378137.0) < 1e-9);

    double px = 2.0, py = 3.0;
    assert(GTIFImageToPCS(gtif, &px, &py) == 1);
    assert(GTIFPCSToImage(gtif, &px, &py) == 1);

    struct PrintCapture cap;
    memset(&cap, 0, sizeof(cap));
    GTIFPrint(gtif, capture_print, &cap);
    assert(strstr(cap.buf, "ProjectedCSTypeGeoKey") != NULL);
    int early_calls = 0;
    GTIFPrint(gtif, stop_print_early, &early_calls);
    assert(early_calls > 1);
    GTIFPrint(gtif, NULL, NULL);

    char imp_path[512];
    snprintf(imp_path, sizeof(imp_path), "%s/import.txt", tmp_dir);
    FILE *ifp = fopen(imp_path, "wb");
    assert(ifp != NULL);
    GTIFPrint(gtif, NULL, ifp);
    fclose(ifp);

    ST_TIFF *st2 = ST_Create();
    GTIF *imp = GTIFNewSimpleTags(st2);
    ifp = fopen(imp_path, "rb");
    assert(ifp != NULL);
    assert(GTIFImport(imp, NULL, ifp) == 1);
    fclose(ifp);
    remove(imp_path);
    unsigned short imp_pcs = 0;
    assert(GTIFKeyGetSHORT(imp, ProjectedCSTypeGeoKey, &imp_pcs, 0, 1) == 1);
    assert(imp_pcs == 32610);
    struct LineFeeder bad_feeder = {"not_geotiff_text\n", 0};
    assert(GTIFImport(imp, feed_line, &bad_feeder) == 0);
    struct LineFeeder feeder = {cap.buf, 0};
    assert(GTIFImport(imp, feed_line, &feeder) == 1);
    GTIFFree(imp);
    ST_Destroy(st2);

    /* Dictionary names/codes (1.0 vs 1.1 + all 6 EPSG domains via GTIFValueNameEx) */
    assert(strcmp(GTIFKeyName(ProjectedCSTypeGeoKey), "ProjectedCSTypeGeoKey") == 0);
    assert(strcmp(GTIFKeyNameEx(gtif, GeogGeodeticDatumGeoKey), "GeogGeodeticDatumGeoKey") == 0);
    assert(strcmp(GTIFValueName(GTModelTypeGeoKey, ModelTypeProjected), "ModelTypeProjected") == 0);
    assert(strstr(GTIFValueNameEx(gtif, ProjectedCSTypeGeoKey, 32610), "WGS84") != NULL);
    assert(strstr(GTIFValueNameEx(gtif, ProjectedCSTypeGeoKey, 3857), "Pseudo-Mercator") != NULL);
    assert(strstr(GTIFValueNameEx(gtif, ProjectedCSTypeGeoKey, 25832), "ETRS89") != NULL);
    assert(strstr(GTIFValueNameEx(gtif, GeographicTypeGeoKey, 4167), "NZGD2000") != NULL);
    assert(strstr(GTIFValueNameEx(gtif, GeogGeodeticDatumGeoKey, 6167), "New Zealand") != NULL);
    assert(strstr(GTIFValueNameEx(gtif, GeogPrimeMeridianGeoKey, 8913), "Oslo") != NULL);
    assert(strstr(GTIFValueNameEx(gtif, GeogEllipsoidGeoKey, 7052), "Clarke") != NULL);
    assert(strstr(GTIFValueNameEx(gtif, ProjLinearUnitsGeoKey, 9036), "kilometre") != NULL);
    assert(strstr(GTIFValueNameEx(gtif, GeogAngularUnitsGeoKey, 9122), "degree") != NULL);
    assert(strstr(GTIFValueNameEx(gtif, ProjectionGeoKey, 19916), "British") != NULL);
    assert(strlen(GTIFValueNameEx(gtif, GeographicTypeGeoKey, 4269)) > 0);
    assert(strlen(GTIFValueNameEx(gtif, GeogGeodeticDatumGeoKey, 6269)) > 0);
    assert(strlen(GTIFValueNameEx(gtif, GeogPrimeMeridianGeoKey, 8901)) > 0);
    assert(strlen(GTIFValueNameEx(gtif, GeogEllipsoidGeoKey, 7019)) > 0);
    assert(strlen(GTIFValueNameEx(gtif, ProjLinearUnitsGeoKey, 9001)) > 0);
    assert(strlen(GTIFValueNameEx(gtif, GeogAngularUnitsGeoKey, 9102)) > 0);
    assert(strlen(GTIFValueNameEx(gtif, ProjectionGeoKey, 16010)) > 0);
    assert(GTIFSetVersionNumbers(gtif, 1, 1, 1) == 1);
    assert(strcmp(GTIFKeyNameEx(gtif, ProjectedCSTypeGeoKey), "ProjectedCRSGeoKey") == 0);
    assert(strcmp(GTIFTypeName(TYPE_SHORT), "Short") == 0);
    assert(strcmp(GTIFTagName(TIFFTAG_GEOPIXELSCALE), "ModelPixelScaleTag") == 0);
    assert(GTIFKeyCode("ProjectedCSTypeGeoKey") == ProjectedCSTypeGeoKey);
    assert(GTIFValueCode(GTModelTypeGeoKey, "ModelTypeProjected") == ModelTypeProjected);
    assert(GTIFTypeCode("Double") == TYPE_DOUBLE);
    assert(GTIFTagCode("ModelTiepointTag") == TIFFTAG_GEOTIEPOINTS);

    GTIFFree(gtif);
    ST_Destroy(st);

    /* Custom TIFFMethod + GTIFNewWithMethodsEx */
    TIFFMethod sm;
    GTIFSetSimpleTagsMethods(&sm);
    assert(sm.get != NULL && sm.set != NULL && sm.type != NULL);
    TIFFMethod dm;
    _GTIFSetDefaultTIFF(&dm);
    assert(dm.get != NULL && dm.set != NULL && dm.type != NULL);

    struct CustomBag bag;
    memset(&bag, 0, sizeof(bag));
    TIFFMethod custom = {bag_get, bag_set, bag_type};
    int user_cookie = 42;
    GTIF *cg = GTIFNewWithMethodsEx(&bag, &custom, test_gt_err_callback, &user_cookie);
    assert(cg != NULL);
    assert(GTIFGetUserData(cg) == &user_cookie);
    assert(GTIFKeySet(cg, GTModelTypeGeoKey, TYPE_SHORT, 1, ModelTypeGeographic) == 1);
    assert(GTIFWriteKeys(cg) == 1);
    GTIF *cg2 = GTIFNewWithMethods(&bag, &custom);
    unsigned short gm = 0;
    assert(GTIFKeyGetSHORT(cg2, GTModelTypeGeoKey, &gm, 0, 1) == 1 && gm == ModelTypeGeographic);
    unsigned short miss_s = 0;
    assert(GTIFKeyGetSHORT(cg, 9999, &miss_s, 0, 1) == 0);
    double miss_d = 0.0;
    assert(GTIFKeyGetDOUBLE(cg, GTModelTypeGeoKey, &miss_d, 0, 1) == 0);
    GTIFFree(cg2);
    GTIFFree(cg);

    GTIF *ex = GTIFNewEx(NULL, test_gt_err_callback, &user_cookie);
    assert(ex != NULL && GTIFGetUserData(ex) == &user_cookie);
    GTIFFree(ex);
}

static void test_xtiff_and_normalize(const char *tmp_dir) {
    XTIFFInitialize();

    char tiff_path[512];
    snprintf(tiff_path, sizeof(tiff_path), "%s/xtiff_test.tif", tmp_dir);

    TIFF *wt = XTIFFOpenExt(tiff_path, "w", NULL);
    assert(wt != NULL);
    GTIF *wg = GTIFNew(wt);
    assert(wg != NULL);
    assert(GTIFSetFromProj4(wg, "+proj=utm +zone=10 +datum=WGS84 +units=m +no_defs") == 1);
    assert(GTIFKeySet(wg, GTCitationGeoKey, TYPE_ASCII, 0, "XTIFF Ascii Citation") == 1);
    assert(GTIFWriteKeys(wg) == 1);
    GTIFFree(wg);
    XTIFFClose(wt);

    TIFF *rt_null_mode = XTIFFOpen(tiff_path, NULL);
    assert(rt_null_mode != NULL);
    XTIFFClose(rt_null_mode);
    assert(XTIFFFdOpen(-1, NULL, NULL) == NULL);
    assert(XTIFFClientOpen(NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL) == NULL);

    TIFF *rt = XTIFFOpen(tiff_path, "r");
    assert(rt != NULL);
    GTIF *rg = GTIFNew(rt);
    assert(rg != NULL);
    char cit_out[64];
    assert(GTIFKeyGetASCII(rg, GTCitationGeoKey, cit_out, (int)sizeof(cit_out)) > 0);
    assert(strcmp(cit_out, "XTIFF Ascii Citation") == 0);
    /* Writing keys onto a read-only XTIFF handle returns 0 cleanly. */
    assert(GTIFKeySet(rg, GTCitationGeoKey, TYPE_ASCII, 0, "RO") == 1);
    assert(GTIFWriteKeys(rg) == 0);

    int own_ctx = 0;
    void *ctx = GTIFGetPROJContext(rg, 1, &own_ctx);
    assert(ctx != NULL && own_ctx == 1);
    /* GTIFFree releases owned pj_context when own_pj_context == 1. */
    GTIF *rg_owned = GTIFNew(rt);
    int own2 = 0;
    void *ctx2 = GTIFGetPROJContext(rg_owned, 1, &own2);
    assert(ctx2 != NULL && own2 == 1);
    GTIFFree(rg_owned);

    GTIFDefn *defn = GTIFAllocDefn();
    assert(defn != NULL);
    assert(GTIFGetDefn(rg, defn) == 1);
    assert(defn->DefnSet == 1);

    char defn_path[512];
    snprintf(defn_path, sizeof(defn_path), "%s/defn.txt", tmp_dir);
    FILE *dfp = fopen(defn_path, "wb");
    assert(dfp != NULL);
    GTIFPrintDefn(defn, dfp);
    GTIFPrintDefnEx(rg, defn, dfp);
    fclose(dfp);
    remove(defn_path);

    char *p4 = GTIFGetProj4Defn(defn);
    assert(p4 != NULL && strstr(p4, "+proj=tmerc") != NULL);
    GTIFFreeMemory(p4);

    double x = 500000.0, y = 4400000.0;
    assert(GTIFProj4ToLatLong(defn, 1, &x, &y) == 1);
    assert(x < -120.0 && y > 35.0);
    assert(GTIFProj4FromLatLong(defn, 1, &x, &y) == 1);
    assert(fabs(x - 500000.0) < 1.0 && fabs(y - 4400000.0) < 1.0);

    GTIFAttachPROJContext(rg, NULL);
    GTIFFreeDefn(defn);
    GTIFFree(rg);
    XTIFFClose(rt);

    /* XTIFFFdOpen & XTIFFFdOpenExt */
#ifdef _WIN32
    int fd = _open(tiff_path, _O_RDONLY | _O_BINARY);
#else
    int fd = open(tiff_path, O_RDONLY);
#endif
    assert(fd >= 0);
    TIFF *ft = XTIFFFdOpen(fd, tiff_path, "r");
    assert(ft != NULL);
    XTIFFClose(ft);

#ifdef _WIN32
    int fd2 = _open(tiff_path, _O_RDONLY | _O_BINARY);
#else
    int fd2 = open(tiff_path, O_RDONLY);
#endif
    assert(fd2 >= 0);
    TIFF *ft2 = XTIFFFdOpenExt(fd2, tiff_path, "r", NULL);
    assert(ft2 != NULL);
    XTIFFClose(ft2);

    TIFF *at = XTIFFOpen(tiff_path, "a");
    assert(at != NULL);
    XTIFFClose(at);
    remove(tiff_path);

    /* XTIFFClientOpen & XTIFFClientOpenExt (with SEEK_END size_proc=NULL + map_proc returning 1) */
    struct MemTiffClient mc;
    memset(&mc, 0, sizeof(mc));
    TIFF *ct = XTIFFClientOpen("mem.tif", "w", &mc, mem_read, mem_write, mem_seek,
                               mem_close, mem_size, mem_map, mem_unmap);
    assert(ct != NULL);
    GTIF *cg = GTIFNew(ct);
    assert(GTIFKeySet(cg, GTModelTypeGeoKey, TYPE_SHORT, 1, ModelTypeProjected) == 1);
    assert(GTIFKeySet(cg, ProjectedCSTypeGeoKey, TYPE_SHORT, 1, 32618) == 1);
    assert(GTIFWriteKeys(cg) == 1);
    GTIFFree(cg);
    XTIFFClose(ct);
    assert(mc.closed == 1 && mc.len > 8);

    mc.pos = 0;
    mc.closed = 0;
    g_mem_unmap_calls = 0;
    TIFF *ct_r = XTIFFClientOpenExt("mem.tif", "r", &mc, mem_read, mem_write, mem_seek,
                                    mem_close, NULL, mem_map_active, mem_unmap_track, NULL);
    assert(ct_r != NULL);
    GTIF *cg_r = GTIFNew(ct_r);
    unsigned short rp = 0;
    assert(GTIFKeyGetSHORT(cg_r, ProjectedCSTypeGeoKey, &rp, 0, 1) == 1 && rp == 32618);
    GTIFFree(cg_r);
    XTIFFClose(ct_r);
    assert(g_mem_unmap_calls == 1);
    free(mc.data);

    /* EPSG Info + Ex variants + Angle + MapSys */
    char *name = NULL;
    short proj_op = 0, uom_len = 0, gcs = 0;
    assert(GTIFGetPCSInfo(32610, &name, &proj_op, &uom_len, &gcs) == 1);
    GTIFFreeMemory(name);
    assert(GTIFGetPCSInfoEx(NULL, 32610, NULL, &proj_op, &uom_len, &gcs) == 1);

    short method = 0;
    double parms[7] = {0};
    assert(GTIFGetProjTRFInfo(proj_op, &name, &method, parms) == 1);
    GTIFFreeMemory(name);
    assert(GTIFGetProjTRFInfoEx(NULL, proj_op, NULL, &method, parms) == 1);

    short datum = 0, pm = 0, uom_ang = 0;
    assert(GTIFGetGCSInfo(4326, &name, &datum, &pm, &uom_ang) == 1);
    GTIFFreeMemory(name);
    assert(GTIFGetGCSInfoEx(NULL, 4326, NULL, &datum, &pm, &uom_ang) == 1);

    short ellip = 0;
    assert(GTIFGetDatumInfo(6326, &name, &ellip) == 1);
    GTIFFreeMemory(name);
    assert(GTIFGetDatumInfoEx(NULL, 6326, NULL, &ellip) == 1);

    double smaj = 0.0, smin = 0.0;
    assert(GTIFGetEllipsoidInfo(7030, &name, &smaj, &smin) == 1);
    GTIFFreeMemory(name);
    assert(GTIFGetEllipsoidInfoEx(NULL, 7030, NULL, &smaj, &smin) == 1);

    double pm_off = 0.0;
    assert(GTIFGetPMInfo(8901, &name, &pm_off) == 1);
    GTIFFreeMemory(name);
    assert(GTIFGetPMInfoEx(NULL, 8901, NULL, &pm_off) == 1);

    double in_m = 0.0;
    assert(GTIFGetUOMLengthInfo(9001, &name, &in_m) == 1);
    GTIFFreeMemory(name);
    assert(GTIFGetUOMLengthInfoEx(NULL, 9001, NULL, &in_m) == 1);

    double in_d = 0.0;
    assert(GTIFGetUOMAngleInfo(9102, &name, &in_d) == 1);
    GTIFFreeMemory(name);
    assert(GTIFGetUOMAngleInfoEx(NULL, 9102, NULL, &in_d) == 1);

    assert(fabs(GTIFAngleToDD(45.0, 9102) - 45.0) < 1e-9);
    assert(fabs(GTIFAngleStringToDD("-122.5", 9102) - (-122.5)) < 1e-9);
    assert(strstr(GTIFDecToDMS(-122.5, "Long", 2), "W") != NULL);

    int pcs_utm = GTIFMapSysToPCS(MapSys_UTM_North, GCS_WGS_84, 10);
    assert(pcs_utm == 32610);
    int proj_utm = GTIFMapSysToProj(MapSys_UTM_North, 10);
    assert(proj_utm == 16010);
    int out_datum = 0, out_zone = 0;
    assert(GTIFPCSToMapSys(32610, &out_datum, &out_zone) == MapSys_UTM_North);
    assert(out_datum == GCS_WGS_84 && out_zone == 10);
    assert(GTIFProjToMapSys(16010, &out_zone) == MapSys_UTM_North);
    assert(out_zone == 10);

    GTIFDeaccessCSV();
}

int main(int argc, char **argv) {
    assert(argc >= 2);
    const char *tmp_dir = argv[1];
    if (argc >= 3 && strcmp(argv[2], "stdin") == 0) {
        ST_TIFF *st = ST_Create();
        GTIF *imp = GTIFNewSimpleTags(st);
        assert(GTIFImport(imp, NULL, NULL) == 1);
        unsigned short pcs = 0;
        assert(GTIFKeyGetSHORT(imp, ProjectedCSTypeGeoKey, &pcs, 0, 1) == 1 && pcs == 32610);
        GTIFPrint(imp, NULL, NULL);
        int own_ctx = 0;
        void *ctx = GTIFGetPROJContext(imp, 1, &own_ctx);
        assert(ctx != NULL && own_ctx == 1);
        int fake_ctx = 1;
        GTIFAttachPROJContext(imp, &fake_ctx);
        assert(GTIFGetPROJContext(imp, 0, &own_ctx) == &fake_ctx && own_ctx == 0);
        GTIFDefn *sdefn = GTIFAllocDefn();
        assert(GTIFGetDefn(imp, sdefn) == 1);
        GTIFFreeDefn(sdefn);
        GTIFAttachPROJContext(imp, NULL);
        assert(GTIFKeyInfo(imp, ProjectedCSTypeGeoKey, NULL, NULL) == 1);
        assert(ST_GetKey(st, TIFFTAG_GEOKEYDIRECTORY, NULL, NULL, NULL) == 0);
        gt_CPLAssert(NULL, NULL, 77);
        gt_CPLAssert("a", "b", 1);
        gtCPLError(CE_Failure, 1, "e");
        gtCPLErrorReset();
        char *ep = NULL;
        (void)GTIFStrtod("1E2", &ep);
        (void)GTIFStrtod("abc", &ep);
        char **et = gtCSLTokenizeStringComplex("a,\"\"", ",", 1, 0);
        gtCSLDestroy(et);
        assert(strcmp(GTIFKeyName(999999), "Unknown-999999") == 0);
        assert(strcmp(GTIFValueName(999999, 5), "Unknown-5") == 0);
        assert(strcmp(GTIFValueNameEx(imp, 999999, 5), "Unknown-5") == 0);
        assert(strcmp(GTIFValueNameEx(imp, ProjectedCSTypeGeoKey, -1), "Unknown--1") == 0);
        assert(strlen(GTIFValueNameEx(imp, GeogAngularUnitsGeoKey, 9109)) > 0);
        assert(strlen(GTIFValueNameEx(imp, ProjLinearUnitsGeoKey, 9110)) > 0);
        assert(strlen(GTIFTagName(999999)) > 0);
        char nm_tif[512];
        snprintf(nm_tif, sizeof(nm_tif), "%s/stdin_nm.tif", tmp_dir);
        TIFF *wnm = XTIFFOpen(nm_tif, "w");
        if (wnm) {
            XTIFFClose(wnm);
            TIFF *rnm = XTIFFOpenExt(nm_tif, NULL, NULL);
            assert(rnm != NULL);
            XTIFFClose(rnm);
            remove(nm_tif);
        }
        assert(XTIFFOpenExt(NULL, NULL, NULL) == NULL);
        assert(XTIFFFdOpenExt(-1, "x", NULL, NULL) == NULL);
        assert(XTIFFClientOpenExt("x", NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL) == NULL);
        GTIFFree(imp);
        ST_Destroy(st);
        printf("cabi_e2e_c11_stdin OK\n");
        return 0;
    }
    test_cpl_and_csl(tmp_dir);
    test_simpletags_and_methods(tmp_dir);
    test_xtiff_and_normalize(tmp_dir);
    printf("cabi_e2e_c11 OK\n");
    return 0;
}
