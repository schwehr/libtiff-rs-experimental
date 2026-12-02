/*
 * Copyright 2026 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cassert>
#include <cmath>
#include <cstring>
#include <iostream>

#include "geo_config.h"
#include "cpl_serv.h"
#include "geotiff.h"
#include "geotiffio.h"
#include "geo_normalize.h"
#include "geo_simpletags.h"
#include "xtiffio.h"

int main() {
    ST_TIFF *st = ST_Create();
    assert(st != nullptr);
    GTIF *gtif = GTIFNewSimpleTags(st);
    assert(gtif != nullptr);

    assert(GTIFKeySet(gtif, GTModelTypeGeoKey, TYPE_SHORT, 1, ModelTypeProjected) == 1);
    assert(GTIFKeySet(gtif, GTRasterTypeGeoKey, TYPE_SHORT, 1, RasterPixelIsArea) == 1);
    assert(GTIFKeySet(gtif, ProjectedCSTypeGeoKey, TYPE_SHORT, 1, 32633) == 1);
    assert(GTIFKeySet(gtif, GTCitationGeoKey, TYPE_ASCII, 0, "C++20 UTM 33N") == 1);
    assert(GTIFWriteKeys(gtif) == 1);

    unsigned short pcs = 0;
    assert(GTIFKeyGetSHORT(gtif, ProjectedCSTypeGeoKey, &pcs, 0, 1) == 1);
    assert(pcs == 32633);

    GTIFDefn *defn = GTIFAllocDefn();
    assert(defn != nullptr);
    assert(GTIFGetDefn(gtif, defn) == 1);
    assert(defn->PCS == 32633);

    char *p4 = GTIFGetProj4Defn(defn);
    assert(p4 != nullptr);
    assert(std::strstr(p4, "+proj=utm") != nullptr);
    GTIFFreeMemory(p4);

    double x = 500000.0;
    double y = 5500000.0;
    assert(GTIFProj4ToLatLong(defn, 1, &x, &y) == 1);
    assert(std::abs(x - 15.0) < 0.05);
    assert(GTIFProj4FromLatLong(defn, 1, &x, &y) == 1);
    assert(std::abs(x - 500000.0) < 1.0);

    gtCPLErrorReset();
    gtCPLError(CE_Warning, CPLE_AppDefined, "cpp20 %s %d", "msg", 99);
    assert(gtCPLGetLastErrorNo() == CPLE_AppDefined);
    gtCPLErrorReset();

    GTIFFreeDefn(defn);
    GTIFFree(gtif);
    ST_Destroy(st);
    std::cout << "cabi_e2e_cpp20 OK\n";
    return 0;
}
