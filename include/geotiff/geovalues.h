/*
 * Copyright 2026 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef LIBGEOTIFF_GEOVALUES_H_
#define LIBGEOTIFF_GEOVALUES_H_

/* GeoTIFF 1.0 and EPSG symbolic value enumerations. */
#define GvCurrentMinorRev 0

#define KvUndefined 0
#define KvUserDefined 32767

#ifdef ValuePair
#undef ValuePair
#endif
#define ValuePair(name, value) name = value,

typedef enum
{
    ModelTypeProjected = 1,
    ModelTypeGeographic = 2,
    ModelTypeGeocentric = 3,
    ModelProjected = ModelTypeProjected,
    ModelGeographic = ModelTypeGeographic,
    ModelGeocentric = ModelTypeGeocentric
} modeltype_t;

typedef enum
{
    RasterPixelIsArea = 1,
    RasterPixelIsPoint = 2
} rastertype_t;

typedef enum
{
#include "epsg_gcs.inc"
    geographic_end
} geographic_t;

typedef enum
{
#include "epsg_datum.inc"
    geodeticdatum_end
} geodeticdatum_t;

typedef enum
{
#include "epsg_units.inc"
    Unit_End
} geounits_t;

typedef enum
{
#include "epsg_ellipse.inc"
    ellipsoid_end
} ellipsoid_t;

typedef enum
{
#include "epsg_pm.inc"
    primemeridian_end
} primemeridian_t;

typedef enum
{
#include "epsg_pcs.inc"
    pcstype_end
} pcstype_t;

typedef enum
{
#include "epsg_proj.inc"
    projection_end
} projection_t;

typedef enum
{
#include "geo_ctrans.inc"
    coordtrans_end
} coordtrans_t;

typedef enum
{
#include "epsg_vertcs.inc"
    vertcs_end
} vertcstype_t;

typedef enum
{
    VDatumBase = 1
} vdatum_t;

#endif /* LIBGEOTIFF_GEOVALUES_H_ */
