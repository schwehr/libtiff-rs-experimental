/*
 * Copyright 2026 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef LIBGEOTIFF_GEOKEYS_H_
#define LIBGEOTIFF_GEOKEYS_H_

/* GeoTIFF GeoKey revision and numeric key ID enumeration. */
#define GvCurrentRevision 1

#ifdef ValuePair
#undef ValuePair
#endif
#define ValuePair(name, value) name = value,

typedef enum
{
    BaseGeoKey = 1024,
#include "geokeys.inc"
#define ONLY_GEOTIFF_V1_1_CHANGES
#include "geokeys_v1_1.inc"
#undef ONLY_GEOTIFF_V1_1_CHANGES
    ReservedEndGeoKey = 32767,
    PrivateBaseGeoKey = 32768,
    PrivateEndGeoKey = 65535,
    EndGeoKey = 65535
} geokey_t;

#endif /* LIBGEOTIFF_GEOKEYS_H_ */
