/*
 * Copyright 2026 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef LIBGEOTIFF_GEONAMES_H_
#define LIBGEOTIFF_GEONAMES_H_

#include "geotiffio.h"

/* Symbolic key/value lookup table definitions for GeoTIFF dictionaries. */
typedef struct _KeyInfo
{
    int ki_key;
    const char *ki_name;
} KeyInfo;

#ifdef ValuePair
#undef ValuePair
#endif
#define ValuePair(token, value) {token, #token},

#define COMMON_VALUES                                                          \
    {KvUndefined, "Undefined"}, {KvUserDefined, "User-Defined"},               \
        ValuePair(KvUndefined, KvUndefined)                                    \
            ValuePair(KvUserDefined, KvUserDefined)

#define END_LIST {-1, 0}

static const KeyInfo _keyInfo[] = {
#include "geokeys.inc"
    END_LIST};

static const KeyInfo _keyInfoV11[] = {
#include "geokeys_v1_1.inc"
    END_LIST};

static const KeyInfo _csdefaultValue[] = {COMMON_VALUES END_LIST};

static const KeyInfo _modeltypeValue[] = {COMMON_VALUES
                                          ValuePair(ModelTypeProjected, 1)
                                          ValuePair(ModelTypeGeographic, 2)
                                          ValuePair(ModelTypeGeocentric, 3)
                                          ValuePair(ModelProjected, 1)
                                          ValuePair(ModelGeographic, 2)
                                          ValuePair(ModelGeocentric, 3)
                                          END_LIST};

static const KeyInfo _rastertypeValue[] = {COMMON_VALUES
                                           ValuePair(RasterPixelIsArea, 1)
                                           ValuePair(RasterPixelIsPoint, 2)
                                           END_LIST};

static const KeyInfo _geounitsValue[] = {COMMON_VALUES
#include "epsg_units.inc"
                                         END_LIST};

static const KeyInfo _geographicValue[] = {COMMON_VALUES
#include "epsg_gcs.inc"
                                           END_LIST};

static const KeyInfo _geodeticdatumValue[] = {COMMON_VALUES
#include "epsg_datum.inc"
                                              END_LIST};

static const KeyInfo _ellipsoidValue[] = {COMMON_VALUES
#include "epsg_ellipse.inc"
                                          END_LIST};

static const KeyInfo _primemeridianValue[] = {COMMON_VALUES
#include "epsg_pm.inc"
                                              END_LIST};

static const KeyInfo _pcstypeValue[] = {COMMON_VALUES
#include "epsg_pcs.inc"
                                        END_LIST};

static const KeyInfo _projectionValue[] = {COMMON_VALUES
#include "epsg_proj.inc"
                                           END_LIST};

static const KeyInfo _coordtransValue[] = {COMMON_VALUES
#include "geo_ctrans.inc"
                                           END_LIST};

static const KeyInfo _vertcstypeValue[] = {COMMON_VALUES
#include "epsg_vertcs.inc"
                                           END_LIST};

static const KeyInfo _vdatumValue[] = {COMMON_VALUES
                                       ValuePair(VDatumBase, 1)
                                       END_LIST};

#endif /* LIBGEOTIFF_GEONAMES_H_ */
