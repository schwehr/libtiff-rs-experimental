/*
 * Copyright 2026 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#include "geo_config.h"
#include "cpl_serv.h"
#include "geotiffio.h"
#include "xtiffio.h"
#include "geo_tiffp.h"
#include "geo_keyp.h"
#include "geo_simpletags.h"
#include "geo_normalize.h"
#include "geonames.h"

#ifdef __cplusplus
#define ALIGNOF(T) alignof(T)
#else
#define ALIGNOF(T) _Alignof(T)
#endif

#define PRINT_INT(name) printf("M %s=%lld\n", #name, (long long)(name))
#define PRINT_U64(name) printf("M %s=%llu\n", #name, (unsigned long long)(name))
#define PRINT_STR(name) printf("M %s=%s\n", #name, (name))
#define PRINT_TYPE(name)                                                       \
    printf("T %s size=%zu align=%zu\n", #name, sizeof(name), ALIGNOF(name))
#define PRINT_STRUCT(name)                                                     \
    printf("S %s size=%zu align=%zu\n", #name, sizeof(name), ALIGNOF(name))
#define PRINT_OFF(st, field)                                                   \
    printf("O %s.%s=%zu\n", #st, #field, offsetof(st, field))
#define ARR_LEN(a) (sizeof(a) / sizeof((a)[0]))

int main(void) {
    /* Version and feature macros */
    PRINT_INT(LIBGEOTIFF_MAJOR_VERSION);
    PRINT_INT(LIBGEOTIFF_MINOR_VERSION);
    PRINT_INT(LIBGEOTIFF_PATCH_VERSION);
    PRINT_INT(LIBGEOTIFF_REV_VERSION);
    PRINT_INT(LIBGEOTIFF_VERSION);
    PRINT_STR(LIBGEOTIFF_STRING_VERSION);
    PRINT_INT(GvCurrentVersion);
    PRINT_INT(GvCurrentRevision);
    PRINT_INT(GvCurrentMinorRev);
    PRINT_INT(GEOTIFF_SPEC_1_0_VERSION);
    PRINT_INT(GEOTIFF_SPEC_1_0_KEY_REVISION);
    PRINT_INT(GEOTIFF_SPEC_1_0_MINOR_REVISION);
    PRINT_INT(GEOTIFF_SPEC_1_1_VERSION);
    PRINT_INT(GEOTIFF_SPEC_1_1_KEY_REVISION);
    PRINT_INT(GEOTIFF_SPEC_1_1_MINOR_REVISION);
    PRINT_INT(LIBGEOTIFF_WARNING);
    PRINT_INT(LIBGEOTIFF_ERROR);
    PRINT_INT(KvUndefined);
    PRINT_INT(KvUserDefined);
    PRINT_INT(MAX_KEYINDEX);
    PRINT_INT(MAX_KEYS);
    PRINT_INT(MAX_VALUES);
    PRINT_INT(MAX_GTIF_PROJPARMS);
    PRINT_INT(GTIFF_LOCAL);
#ifdef GEOTIFF_HAVE_STRINGS_H
    PRINT_INT(GEOTIFF_HAVE_STRINGS_H);
#endif

#ifdef HAVE_TIFFClientOpenExt
    printf("M HAVE_TIFFClientOpenExt=1\n");
#endif
#ifdef GEO_NORMALIZE_DISABLE_TOWGS84
    printf("M GEO_NORMALIZE_DISABLE_TOWGS84=1\n");
#else
    printf("M GEO_NORMALIZE_DISABLE_TOWGS84=0\n");
#endif

    /* Extended TIFF tags and print flags */
    PRINT_INT(TIFFTAG_GEOPIXELSCALE);
    PRINT_INT(TIFFTAG_INTERGRAPH_MATRIX);
    PRINT_INT(TIFFTAG_GEOTIEPOINTS);
    PRINT_INT(TIFFTAG_GEOTRANSMATRIX);
    PRINT_INT(TIFFTAG_GEOKEYDIRECTORY);
    PRINT_INT(TIFFTAG_GEODOUBLEPARAMS);
    PRINT_INT(TIFFTAG_GEOASCIIPARAMS);
    PRINT_INT(GTIFF_PIXELSCALE);
    PRINT_INT(GTIFF_INTERGRAPH_MATRIX);
    PRINT_INT(GTIFF_TIEPOINTS);
    PRINT_INT(GTIFF_TRANSMATRIX);
    PRINT_INT(GTIFF_GEOKEYDIRECTORY);
    PRINT_INT(GTIFF_DOUBLEPARAMS);
    PRINT_INT(GTIFF_ASCIIPARAMS);
    PRINT_U64(TIFFPRINT_GEOKEYDIRECTORY);
    PRINT_U64(TIFFPRINT_GEOKEYPARAMS);

    /* SimpleTags, MapSys, and CPL constants */
    PRINT_INT(STT_SHORT);
    PRINT_INT(STT_DOUBLE);
    PRINT_INT(STT_ASCII);
    PRINT_INT(MapSys_UTM_North);
    PRINT_INT(MapSys_UTM_South);
    PRINT_INT(MapSys_State_Plane_27);
    PRINT_INT(MapSys_State_Plane_83);
    PRINT_INT(FALSE);
    PRINT_INT(TRUE);
    PRINT_INT(CPLE_AppDefined);
    PRINT_INT(CPLE_OutOfMemory);
    PRINT_INT(CPLE_FileIO);
    PRINT_INT(CPLE_OpenFailed);
    PRINT_INT(CPLE_IllegalArg);
    PRINT_INT(CPLE_NotSupported);
    PRINT_INT(CPLE_AssertionFailed);
    PRINT_INT(CPLE_NoWriteAccess);

    /* Enum values */
    PRINT_INT(CE_None);
    PRINT_INT(CE_Log);
    PRINT_INT(CE_Warning);
    PRINT_INT(CE_Failure);
    PRINT_INT(CE_Fatal);

    PRINT_INT(TYPE_BYTE);
    PRINT_INT(TYPE_SHORT);
    PRINT_INT(TYPE_LONG);
    PRINT_INT(TYPE_RATIONAL);
    PRINT_INT(TYPE_ASCII);
    PRINT_INT(TYPE_FLOAT);
    PRINT_INT(TYPE_DOUBLE);
    PRINT_INT(TYPE_SBYTE);
    PRINT_INT(TYPE_SSHORT);
    PRINT_INT(TYPE_SLONG);
    PRINT_INT(TYPE_UNKNOWN);

    PRINT_INT(FLAG_FILE_OPEN);
    PRINT_INT(FLAG_FILE_MODIFIED);

    PRINT_INT(BaseGeoKey);
    PRINT_INT(GTModelTypeGeoKey);
    PRINT_INT(GTRasterTypeGeoKey);
    PRINT_INT(GTCitationGeoKey);
    PRINT_INT(GeographicTypeGeoKey);
    PRINT_INT(GeogCitationGeoKey);
    PRINT_INT(GeogGeodeticDatumGeoKey);
    PRINT_INT(GeogPrimeMeridianGeoKey);
    PRINT_INT(GeogLinearUnitsGeoKey);
    PRINT_INT(GeogLinearUnitSizeGeoKey);
    PRINT_INT(GeogAngularUnitsGeoKey);
    PRINT_INT(GeogAngularUnitSizeGeoKey);
    PRINT_INT(GeogEllipsoidGeoKey);
    PRINT_INT(GeogSemiMajorAxisGeoKey);
    PRINT_INT(GeogSemiMinorAxisGeoKey);
    PRINT_INT(GeogInvFlatteningGeoKey);
    PRINT_INT(GeogAzimuthUnitsGeoKey);
    PRINT_INT(GeogPrimeMeridianLongGeoKey);
    PRINT_INT(GeogTOWGS84GeoKey);
    PRINT_INT(ProjectedCSTypeGeoKey);
    PRINT_INT(PCSCitationGeoKey);
    PRINT_INT(ProjectionGeoKey);
    PRINT_INT(ProjCoordTransGeoKey);
    PRINT_INT(ProjLinearUnitsGeoKey);
    PRINT_INT(ProjLinearUnitSizeGeoKey);
    PRINT_INT(ProjStdParallel1GeoKey);
    PRINT_INT(ProjStdParallelGeoKey);
    PRINT_INT(ProjStdParallel2GeoKey);
    PRINT_INT(ProjNatOriginLongGeoKey);
    PRINT_INT(ProjOriginLongGeoKey);
    PRINT_INT(ProjNatOriginLatGeoKey);
    PRINT_INT(ProjOriginLatGeoKey);
    PRINT_INT(ProjFalseEastingGeoKey);
    PRINT_INT(ProjFalseNorthingGeoKey);
    PRINT_INT(ProjFalseOriginLongGeoKey);
    PRINT_INT(ProjFalseOriginLatGeoKey);
    PRINT_INT(ProjFalseOriginEastingGeoKey);
    PRINT_INT(ProjFalseOriginNorthingGeoKey);
    PRINT_INT(ProjCenterLongGeoKey);
    PRINT_INT(ProjCenterLatGeoKey);
    PRINT_INT(ProjCenterEastingGeoKey);
    PRINT_INT(ProjCenterNorthingGeoKey);
    PRINT_INT(ProjScaleAtNatOriginGeoKey);
    PRINT_INT(ProjScaleAtOriginGeoKey);
    PRINT_INT(ProjScaleAtCenterGeoKey);
    PRINT_INT(ProjAzimuthAngleGeoKey);
    PRINT_INT(ProjStraightVertPoleLongGeoKey);
    PRINT_INT(ProjRectifiedGridAngleGeoKey);
    PRINT_INT(VerticalCSTypeGeoKey);
    PRINT_INT(VerticalCitationGeoKey);
    PRINT_INT(VerticalDatumGeoKey);
    PRINT_INT(VerticalUnitsGeoKey);
    PRINT_INT(CoordinateEpochGeoKey);
    PRINT_INT(GeodeticCRSGeoKey);
    PRINT_INT(GeodeticCitationGeoKey);
    PRINT_INT(GeodeticDatumGeoKey);
    PRINT_INT(PrimeMeridianGeoKey);
    PRINT_INT(EllipsoidGeoKey);
    PRINT_INT(EllipsoidSemiMajorAxisGeoKey);
    PRINT_INT(EllipsoidSemiMinorAxisGeoKey);
    PRINT_INT(EllipsoidInvFlatteningGeoKey);
    PRINT_INT(PrimeMeridianLongitudeGeoKey);
    PRINT_INT(ProjectedCRSGeoKey);
    PRINT_INT(ProjectedCitationGeoKey);
    PRINT_INT(ProjMethodGeoKey);
    PRINT_INT(VerticalGeoKey);
    PRINT_INT(ReservedEndGeoKey);
    PRINT_INT(PrivateBaseGeoKey);
    PRINT_INT(PrivateEndGeoKey);
    PRINT_INT(EndGeoKey);

    PRINT_INT(ModelTypeProjected);
    PRINT_INT(ModelTypeGeographic);
    PRINT_INT(ModelTypeGeocentric);
    PRINT_INT(ModelProjected);
    PRINT_INT(ModelGeographic);
    PRINT_INT(ModelGeocentric);
    PRINT_INT(RasterPixelIsArea);
    PRINT_INT(RasterPixelIsPoint);
    PRINT_INT(GCS_WGS_84);
    PRINT_INT(geographic_end);
    PRINT_INT(Datum_WGS84);
    PRINT_INT(geodeticdatum_end);
    PRINT_INT(Linear_Meter);
    PRINT_INT(Angular_Degree);
    PRINT_INT(Unit_End);
    PRINT_INT(Ellipse_WGS_84);
    PRINT_INT(ellipsoid_end);
    PRINT_INT(PM_Greenwich);
    PRINT_INT(primemeridian_end);
    PRINT_INT(PCS_WGS84_UTM_zone_1N);
    PRINT_INT(pcstype_end);
    PRINT_INT(Proj_UTM_zone_1N);
    PRINT_INT(projection_end);
    PRINT_INT(CT_TransverseMercator);
    PRINT_INT(CT_HotineObliqueMercatorAzimuthCenter);
    PRINT_INT(CT_CylindricalEqualArea);
    PRINT_INT(coordtrans_end);
    PRINT_INT(VertCS_WGS_84_ellipsoid);
    PRINT_INT(vertcs_end);
    PRINT_INT(VDatumBase);

    /* Primitive, callback, and enum types */
    PRINT_TYPE(CPLErr);
    PRINT_TYPE(geokey_t);
    PRINT_TYPE(tagtype_t);
    PRINT_TYPE(gtiff_flags);
    PRINT_TYPE(modeltype_t);
    PRINT_TYPE(rastertype_t);
    PRINT_TYPE(geographic_t);
    PRINT_TYPE(geodeticdatum_t);
    PRINT_TYPE(geounits_t);
    PRINT_TYPE(ellipsoid_t);
    PRINT_TYPE(primemeridian_t);
    PRINT_TYPE(pcstype_t);
    PRINT_TYPE(projection_t);
    PRINT_TYPE(coordtrans_t);
    PRINT_TYPE(vertcstype_t);
    PRINT_TYPE(vdatum_t);
    PRINT_TYPE(tifftag_t);
    PRINT_TYPE(geocode_t);
    PRINT_TYPE(dblparam_t);
    PRINT_TYPE(pinfo_t);
    PRINT_TYPE(gdata_t);
    PRINT_TYPE(gsize_t);
    PRINT_TYPE(STIFF);
    PRINT_TYPE(GTIFPrintMethod);
    PRINT_TYPE(GTIFReadMethod);
    PRINT_TYPE(GTErrorCallback);
    PRINT_TYPE(GTGetFunction);
    PRINT_TYPE(GTSetFunction);
    PRINT_TYPE(GTTypeFunction);

    /* Struct sizes, alignments, and field offsets */
    PRINT_STRUCT(TIFFMethod);
    PRINT_OFF(TIFFMethod, get);
    PRINT_OFF(TIFFMethod, set);
    PRINT_OFF(TIFFMethod, type);

    PRINT_STRUCT(GeoKey);
    PRINT_OFF(GeoKey, gk_key);
    PRINT_OFF(GeoKey, gk_size);
    PRINT_OFF(GeoKey, gk_type);
    PRINT_OFF(GeoKey, gk_count);
    PRINT_OFF(GeoKey, gk_data);

    PRINT_STRUCT(KeyEntry);
    PRINT_OFF(KeyEntry, ent_key);
    PRINT_OFF(KeyEntry, ent_location);
    PRINT_OFF(KeyEntry, ent_count);
    PRINT_OFF(KeyEntry, ent_val_offset);

    PRINT_STRUCT(KeyHeader);
    PRINT_OFF(KeyHeader, hdr_version);
    PRINT_OFF(KeyHeader, hdr_rev_major);
    PRINT_OFF(KeyHeader, hdr_rev_minor);
    PRINT_OFF(KeyHeader, hdr_num_keys);

    PRINT_STRUCT(TempKeyData);
    PRINT_OFF(TempKeyData, tk_asciiParams);
    PRINT_OFF(TempKeyData, tk_asciiParamsLength);
    PRINT_OFF(TempKeyData, tk_asciiParamsOffset);

    PRINT_STRUCT(GTIF);
    PRINT_OFF(GTIF, gt_tif);
    PRINT_OFF(GTIF, gt_methods);
    PRINT_OFF(GTIF, gt_flags);
    PRINT_OFF(GTIF, gt_version);
    PRINT_OFF(GTIF, gt_rev_major);
    PRINT_OFF(GTIF, gt_rev_minor);
    PRINT_OFF(GTIF, gt_num_keys);
    PRINT_OFF(GTIF, gt_keys);
    PRINT_OFF(GTIF, gt_keyindex);
    PRINT_OFF(GTIF, gt_keymin);
    PRINT_OFF(GTIF, gt_keymax);
    PRINT_OFF(GTIF, gt_short);
    PRINT_OFF(GTIF, gt_double);
    PRINT_OFF(GTIF, gt_nshorts);
    PRINT_OFF(GTIF, gt_ndoubles);
    PRINT_OFF(GTIF, gt_error_callback);
    PRINT_OFF(GTIF, gt_user_data);
    PRINT_OFF(GTIF, pj_context);
    PRINT_OFF(GTIF, own_pj_context);
    PRINT_OFF(GTIF, szTmpBufferForGTIFValueNameEx);

    PRINT_STRUCT(KeyInfo);
    PRINT_OFF(KeyInfo, ki_key);
    PRINT_OFF(KeyInfo, ki_name);

    PRINT_STRUCT(ST_KEY);
    PRINT_OFF(ST_KEY, tag);
    PRINT_OFF(ST_KEY, count);
    PRINT_OFF(ST_KEY, type);
    PRINT_OFF(ST_KEY, data);

    PRINT_STRUCT(ST_TIFF);
    PRINT_OFF(ST_TIFF, key_count);
    PRINT_OFF(ST_TIFF, key_list);

    PRINT_STRUCT(GTIFDefn);
    PRINT_OFF(GTIFDefn, Model);
    PRINT_OFF(GTIFDefn, PCS);
    PRINT_OFF(GTIFDefn, GCS);
    PRINT_OFF(GTIFDefn, UOMLength);
    PRINT_OFF(GTIFDefn, UOMLengthInMeters);
    PRINT_OFF(GTIFDefn, UOMAngle);
    PRINT_OFF(GTIFDefn, UOMAngleInDegrees);
    PRINT_OFF(GTIFDefn, Datum);
    PRINT_OFF(GTIFDefn, PM);
    PRINT_OFF(GTIFDefn, PMLongToGreenwich);
    PRINT_OFF(GTIFDefn, Ellipsoid);
    PRINT_OFF(GTIFDefn, SemiMajor);
    PRINT_OFF(GTIFDefn, SemiMinor);
#ifndef GEO_NORMALIZE_DISABLE_TOWGS84
    PRINT_OFF(GTIFDefn, TOWGS84Count);
    PRINT_OFF(GTIFDefn, TOWGS84);
#endif
    PRINT_OFF(GTIFDefn, ProjCode);
    PRINT_OFF(GTIFDefn, Projection);
    PRINT_OFF(GTIFDefn, CTProjection);
    PRINT_OFF(GTIFDefn, nParms);
    PRINT_OFF(GTIFDefn, ProjParm);
    PRINT_OFF(GTIFDefn, ProjParmId);
    PRINT_OFF(GTIFDefn, MapSys);
    PRINT_OFF(GTIFDefn, Zone);
    PRINT_OFF(GTIFDefn, DefnSet);

    /* geonames.h array lengths and sentinel validation */
    printf("N _keyInfo=%zu\n", ARR_LEN(_keyInfo));
    printf("N _keyInfoV11=%zu\n", ARR_LEN(_keyInfoV11));
    printf("N _csdefaultValue=%zu\n", ARR_LEN(_csdefaultValue));
    printf("N _modeltypeValue=%zu\n", ARR_LEN(_modeltypeValue));
    printf("N _rastertypeValue=%zu\n", ARR_LEN(_rastertypeValue));
    printf("N _geounitsValue=%zu\n", ARR_LEN(_geounitsValue));
    printf("N _geographicValue=%zu\n", ARR_LEN(_geographicValue));
    printf("N _geodeticdatumValue=%zu\n", ARR_LEN(_geodeticdatumValue));
    printf("N _ellipsoidValue=%zu\n", ARR_LEN(_ellipsoidValue));
    printf("N _primemeridianValue=%zu\n", ARR_LEN(_primemeridianValue));
    printf("N _pcstypeValue=%zu\n", ARR_LEN(_pcstypeValue));
    printf("N _projectionValue=%zu\n", ARR_LEN(_projectionValue));
    printf("N _coordtransValue=%zu\n", ARR_LEN(_coordtransValue));
    printf("N _vertcstypeValue=%zu\n", ARR_LEN(_vertcstypeValue));
    printf("N _vdatumValue=%zu\n", ARR_LEN(_vdatumValue));

    for (size_t i = 0; i + 1 < ARR_LEN(_keyInfo); i++) {
        printf("K10 %zu=%d:%s\n", i, _keyInfo[i].ki_key, _keyInfo[i].ki_name);
    }
    for (size_t i = 0; i + 1 < ARR_LEN(_keyInfoV11); i++) {
        printf("K11 %zu=%d:%s\n", i, _keyInfoV11[i].ki_key,
               _keyInfoV11[i].ki_name);
    }
    printf("END %d:%p\n", _keyInfo[ARR_LEN(_keyInfo) - 1].ki_key,
           (const void *)_keyInfo[ARR_LEN(_keyInfo) - 1].ki_name);

#ifdef LINK_LIBGEOTIFF
    printf("G _gtiff_size=");
    for (size_t i = 0; i < 12; i++) {
        printf("%s%lld", i ? "," : "", (long long)_gtiff_size[i]);
    }
    printf("\n");
#endif

    return 0;
}
