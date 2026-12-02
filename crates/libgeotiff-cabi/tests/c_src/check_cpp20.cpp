/*
 * Copyright 2026 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

#include <type_traits>

#include "geo_config.h"
#include "cpl_serv.h"
#include "geotiffio.h"
#include "xtiffio.h"
#include "geo_tiffp.h"
#include "geo_keyp.h"
#include "geo_simpletags.h"
#include "geo_normalize.h"
#include "geonames.h"

static_assert(LIBGEOTIFF_MAJOR_VERSION == 1);
static_assert(LIBGEOTIFF_MINOR_VERSION == 7);
static_assert(LIBGEOTIFF_PATCH_VERSION == 4);
static_assert(LIBGEOTIFF_VERSION == 1740);
static_assert(GvCurrentVersion == 1);
static_assert(GEOTIFF_SPEC_1_0_VERSION == 1);
static_assert(GEOTIFF_SPEC_1_1_MINOR_REVISION == 1);

static_assert(std::is_standard_layout_v<TIFFMethod>);
static_assert(std::is_standard_layout_v<GeoKey>);
static_assert(std::is_standard_layout_v<KeyEntry>);
static_assert(std::is_standard_layout_v<KeyHeader>);
static_assert(std::is_standard_layout_v<TempKeyData>);
static_assert(std::is_standard_layout_v<GTIF>);
static_assert(std::is_standard_layout_v<KeyInfo>);
static_assert(std::is_standard_layout_v<ST_KEY>);
static_assert(std::is_standard_layout_v<ST_TIFF>);
static_assert(std::is_standard_layout_v<GTIFDefn>);

void verify_cpp20_geotiff_abi(GTIF *gtif, ST_TIFF *st, GTIFDefn *defn,
                              TIFF *tif, FILE *fp);

void verify_cpp20_geotiff_abi(GTIF *gtif, ST_TIFF *st, GTIFDefn *defn,
                              TIFF *tif, FILE *fp) {
    if (false) {
        (void)GTIFNew(tif);
        (void)GTIFNewSimpleTags(st);
        (void)GTIFSetVersionNumbers(gtif, 1, 1, 1);
        (void)GTIFKeySet(gtif, GTModelTypeGeoKey, TYPE_SHORT, 1,
                         ModelTypeProjected);
        (void)GTIFWriteKeys(gtif);
        (void)GTIFFree(gtif);
        (void)XTIFFInitialize();
        (void)XTIFFClose(tif);
        (void)ST_Create();
        (void)ST_Destroy(st);
        (void)GTIFGetDefn(gtif, defn);
        (void)GTIFPrintDefnEx(gtif, defn, fp);
        (void)GTIFGetProj4Defn(defn);
        (void)GTIFSetFromProj4(gtif, "+proj=longlat +datum=WGS84");
        (void)gtCPLMalloc(8);
        (void)_gtiff_size[0];
        (void)_keyInfo[0].ki_key;
    }
}
