/*
 * Copyright 2026 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef GEO_NORMALIZE_H_INCLUDED
#define GEO_NORMALIZE_H_INCLUDED

#include <stdio.h>

#include "geotiff.h"

#ifdef __cplusplus
extern "C"
{
#endif

#define MAX_GTIF_PROJPARMS 10

    /* Normalized projection and coordinate reference system definition. */
    typedef struct
    {
        short Model;
        short PCS;
        short GCS;
        short UOMLength;
        double UOMLengthInMeters;
        short UOMAngle;
        double UOMAngleInDegrees;
        short Datum;
        short PM;
        double PMLongToGreenwich;
        short Ellipsoid;
        double SemiMajor;
        double SemiMinor;
#ifndef GEO_NORMALIZE_DISABLE_TOWGS84
        short TOWGS84Count;
        double TOWGS84[7];
#endif
        short ProjCode;
        short Projection;
        short CTProjection;
        int nParms;
        double ProjParm[MAX_GTIF_PROJPARMS];
        int ProjParmId[MAX_GTIF_PROJPARMS];
        int MapSys;
        int Zone;
        int DefnSet;
    } GTIFDefn;

#define MapSys_UTM_North -9001
#define MapSys_UTM_South -9002
#define MapSys_State_Plane_27 -9003
#define MapSys_State_Plane_83 -9004

    extern int GTIF_DLL GTIFGetPCSInfoEx(void *ctx, int nPCSCode,
                                         char **ppszEPSGName, short *pnProjOp,
                                         short *pnUOMLengthCode,
                                         short *pnGeogCS);
    extern int GTIF_DLL GTIFGetPCSInfo(int nPCSCode, char **ppszEPSGName,
                                       short *pnProjOp, short *pnUOMLengthCode,
                                       short *pnGeogCS);

    extern int GTIF_DLL GTIFGetProjTRFInfoEx(void *ctx, int nProjTRFCode,
                                             char **ppszProjTRFName,
                                             short *pnProjMethod,
                                             double *padfProjParams);
    extern int GTIF_DLL GTIFGetProjTRFInfo(int nProjTRFCode,
                                           char **ppszProjTRFName,
                                           short *pnProjMethod,
                                           double *padfProjParams);

    extern int GTIF_DLL GTIFGetGCSInfoEx(void *ctx, int nGCSCode,
                                         char **ppszName, short *pnDatum,
                                         short *pnPM, short *pnUOMAngle);
    extern int GTIF_DLL GTIFGetGCSInfo(int nGCSCode, char **ppszName,
                                       short *pnDatum, short *pnPM,
                                       short *pnUOMAngle);

    extern int GTIF_DLL GTIFGetDatumInfoEx(void *ctx, int nDatumCode,
                                           char **ppszName,
                                           short *pnEllipsoid);
    extern int GTIF_DLL GTIFGetDatumInfo(int nDatumCode, char **ppszName,
                                         short *pnEllipsoid);

    extern int GTIF_DLL GTIFGetEllipsoidInfoEx(void *ctx, int nEllipseCode,
                                               char **ppszName,
                                               double *pdfSemiMajor,
                                               double *pdfSemiMinor);
    extern int GTIF_DLL GTIFGetEllipsoidInfo(int nEllipsoid, char **ppszName,
                                             double *pdfSemiMajor,
                                             double *pdfSemiMinor);

    extern int GTIF_DLL GTIFGetPMInfoEx(void *ctx, int nPMCode, char **ppszName,
                                        double *pdfOffset);
    extern int GTIF_DLL GTIFGetPMInfo(int nPM, char **ppszName,
                                      double *pdfLongToGreenwich);

    extern double GTIF_DLL GTIFAngleStringToDD(const char *pszAngle,
                                               int nUOMAngle);

    extern int GTIF_DLL GTIFGetUOMLengthInfoEx(void *ctx, int nUOMLengthCode,
                                               char **ppszUOMName,
                                               double *pdfInMeters);
    extern int GTIF_DLL GTIFGetUOMLengthInfo(int nUOMLengthCode,
                                             char **ppszUOMName,
                                             double *pdfInMeters);

    extern int GTIF_DLL GTIFGetUOMAngleInfoEx(void *ctx, int nUOMAngleCode,
                                              char **ppszUOMName,
                                              double *pdfInDegrees);
    extern int GTIF_DLL GTIFGetUOMAngleInfo(int nUOMAngleCode,
                                            char **ppszUOMName,
                                            double *pdfInDegrees);

    extern double GTIF_DLL GTIFAngleToDD(double dfAngle, int nUOMAngle);
    extern void GTIF_DLL GTIFFreeMemory(char *);

    extern void GTIF_DLL GTIFAttachPROJContext(GTIF *psGTIF, void *pjContext);
    extern void GTIF_DLL *GTIFGetPROJContext(GTIF *psGTIF,
                                             int instantiateIfNeeded,
                                             int *out_gtif_own_pj_context);

    extern int GTIF_DLL GTIFGetDefn(GTIF *psGTIF, GTIFDefn *psDefn);
    extern void GTIF_DLL GTIFPrintDefn(GTIFDefn *, FILE *);
    extern void GTIF_DLL GTIFPrintDefnEx(GTIF *psGTIF, GTIFDefn *, FILE *);
    extern GTIFDefn GTIF_DLL *GTIFAllocDefn(void);
    extern void GTIF_DLL GTIFFreeDefn(GTIFDefn *);

    extern const char GTIF_DLL *GTIFDecToDMS(double, const char *, int);

    extern int GTIF_DLL GTIFMapSysToPCS(int MapSys, int Datum, int nZone);
    extern int GTIF_DLL GTIFMapSysToProj(int MapSys, int nZone);
    extern int GTIF_DLL GTIFPCSToMapSys(int PCSCode, int *pDatum, int *pZone);
    extern int GTIF_DLL GTIFProjToMapSys(int ProjCode, int *pZone);

    extern char GTIF_DLL *GTIFGetProj4Defn(GTIFDefn *);
    extern int GTIF_DLL GTIFProj4ToLatLong(GTIFDefn *, int, double *, double *);
    extern int GTIF_DLL GTIFProj4FromLatLong(GTIFDefn *, int, double *,
                                             double *);
    extern int GTIF_DLL GTIFSetFromProj4(GTIF *gtif, const char *proj4);

    extern void GTIF_DLL GTIFDeaccessCSV(void);

#ifdef __cplusplus
}
#endif

#endif /* GEO_NORMALIZE_H_INCLUDED */
