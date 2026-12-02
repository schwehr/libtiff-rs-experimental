// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Map System (`MapSys_*`) code conversions between EPSG PCS, `GeoTIFF` `ProjectionGeoKey`,
//! and UTM / State Plane zone numbers matching `libgeotiff 1.7.4`.

use crate::dict::KV_USER_DEFINED;

/// `MapSys_UTM_North` (`-9001`).
pub const MAPSYS_UTM_NORTH: i32 = -9001;
/// `MapSys_UTM_South` (`-9002`).
pub const MAPSYS_UTM_SOUTH: i32 = -9002;
/// `MapSys_State_Plane_27` (`-9003`).
pub const MAPSYS_STATE_PLANE_27: i32 = -9003;
/// `MapSys_State_Plane_83` (`-9004`).
pub const MAPSYS_STATE_PLANE_83: i32 = -9004;

const KV_USER_DEFINED_I32: i32 = KV_USER_DEFINED as i32;

const DATUM_NAD27: i32 = 4267;
const DATUM_NAD83: i32 = 4269;
const DATUM_WGS72: i32 = 4322;
const DATUM_WGS72BE: i32 = 4324;
const DATUM_WGS84: i32 = 4326;

/// Pairs `(state_plane_proj_offset, epsg_pcs_code)` matching `libgeotiff`'s
/// `StatePlaneTable` (where `ProjectionGeoKey = 10000 + offset`).
const STATE_PLANE_PCS_TABLE: &[(i32, i32)] = &[
    (101, 26729),
    (102, 26730),
    (131, 26929),
    (132, 26930),
    (201, 26748),
    (202, 26749),
    (203, 26750),
    (231, 26948),
    (232, 26949),
    (233, 26950),
    (301, 26751),
    (302, 26752),
    (331, 26951),
    (332, 26952),
    (401, 26741),
    (402, 26742),
    (403, 26743),
    (404, 26744),
    (405, 26745),
    (406, 26746),
    (407, 26747),
    (431, 26941),
    (432, 26942),
    (433, 26943),
    (434, 26944),
    (435, 26945),
    (436, 26946),
    (501, 26753),
    (502, 26754),
    (503, 26755),
    (531, 26953),
    (532, 26954),
    (533, 26955),
    (600, 26756),
    (630, 26956),
    (700, 26757),
    (730, 26957),
    (901, 26758),
    (902, 26759),
    (903, 26760),
    (931, 26958),
    (932, 26959),
    (933, 26960),
    (1001, 26766),
    (1002, 26767),
    (1031, 26966),
    (1032, 26967),
    (1101, 26768),
    (1102, 26769),
    (1103, 26770),
    (1131, 26968),
    (1132, 26969),
    (1133, 26970),
    (1201, 26771),
    (1202, 26772),
    (1231, 26971),
    (1232, 26972),
    (1301, 26773),
    (1302, 26774),
    (1331, 26973),
    (1332, 26974),
    (1401, 26775),
    (1402, 26776),
    (1431, 26975),
    (1432, 26976),
    (1501, 26777),
    (1502, 26778),
    (1531, 26977),
    (1532, 26978),
    (1601, 26779),
    (1602, 26780),
    (1632, 26980),
    (1701, 26781),
    (1702, 26782),
    (1731, 26981),
    (1732, 26982),
    (1801, 26783),
    (1802, 26784),
    (1831, 26983),
    (1832, 26984),
    (1900, 26785),
    (1930, 26985),
    (2001, 26786),
    (2002, 26787),
    (2031, 26986),
    (2032, 26987),
    (2111, 26788),
    (2112, 26789),
    (2113, 26790),
    (2141, 26988),
    (2142, 26989),
    (2143, 26990),
    (2201, 26791),
    (2202, 26792),
    (2203, 26793),
    (2231, 26991),
    (2232, 26992),
    (2233, 26993),
    (2301, 26794),
    (2302, 26795),
    (2331, 26994),
    (2332, 26995),
    (2401, 26796),
    (2402, 26797),
    (2403, 26798),
    (2431, 26996),
    (2432, 26997),
    (2433, 26998),
    (2501, 32001),
    (2502, 32002),
    (2503, 32003),
    (2530, 32100),
    (2601, 32005),
    (2602, 32006),
    (2630, 32104),
    (2701, 32007),
    (2702, 32008),
    (2703, 32009),
    (2731, 32107),
    (2732, 32108),
    (2733, 32109),
    (2800, 32010),
    (2830, 32110),
    (2900, 32011),
    (2930, 32111),
    (3001, 32012),
    (3002, 32013),
    (3003, 32014),
    (3031, 32112),
    (3032, 32113),
    (3033, 32114),
    (3101, 32015),
    (3102, 32016),
    (3103, 32017),
    (3104, 32018),
    (3131, 32115),
    (3132, 32116),
    (3133, 32117),
    (3134, 32118),
    (3200, 32019),
    (3230, 32119),
    (3301, 32020),
    (3302, 32021),
    (3331, 32120),
    (3332, 32121),
    (3401, 32022),
    (3402, 32023),
    (3431, 32122),
    (3432, 32123),
    (3501, 32024),
    (3502, 32025),
    (3531, 32124),
    (3532, 32125),
    (3601, 32026),
    (3602, 32027),
    (3631, 32126),
    (3632, 32127),
    (3701, 32028),
    (3702, 32029),
    (3731, 32128),
    (3732, 32129),
    (3800, 32030),
    (3830, 32130),
    (3901, 32031),
    (3902, 32033),
    (3930, 32133),
    (4001, 32034),
    (4002, 32035),
    (4031, 32134),
    (4032, 32135),
    (4100, 2204),
    (4130, 32136),
    (4201, 32037),
    (4202, 32038),
    (4203, 32039),
    (4204, 32040),
    (4205, 32041),
    (4231, 32137),
    (4232, 32138),
    (4233, 32139),
    (4234, 32140),
    (4235, 32141),
    (4301, 32042),
    (4302, 32043),
    (4303, 32044),
    (4331, 32142),
    (4332, 32143),
    (4333, 32144),
    (4400, 32045),
    (4430, 32145),
    (4501, 32046),
    (4502, 32047),
    (4531, 32146),
    (4532, 32147),
    (4601, 32048),
    (4602, 32049),
    (4631, 32148),
    (4632, 32149),
    (4701, 32050),
    (4702, 32051),
    (4731, 32150),
    (4732, 32151),
    (4801, 32052),
    (4802, 32053),
    (4803, 32054),
    (4831, 32152),
    (4832, 32153),
    (4833, 32154),
    (4901, 32055),
    (4902, 32056),
    (4903, 32057),
    (4904, 32058),
    (4931, 32155),
    (4932, 32156),
    (4933, 32157),
    (4934, 32158),
    (5001, 26731),
    (5002, 26732),
    (5003, 26733),
    (5004, 26734),
    (5005, 26735),
    (5006, 26736),
    (5007, 26737),
    (5008, 26738),
    (5009, 26739),
    (5010, 26740),
    (5031, 26931),
    (5032, 26932),
    (5033, 26933),
    (5034, 26934),
    (5035, 26935),
    (5036, 26936),
    (5037, 26937),
    (5038, 26938),
    (5039, 26939),
    (5040, 26940),
    (5101, 26761),
    (5102, 26762),
    (5103, 26763),
    (5104, 26764),
    (5105, 26765),
    (5131, 26961),
    (5132, 26962),
    (5133, 26963),
    (5134, 26964),
    (5135, 26965),
    (5201, 32059),
    (5230, 32161),
    (5302, 2204),
    (5303, 2205),
];

const fn checked_zone_offset(base: i32, zone: i32) -> i32 {
    match base.checked_add(zone) {
        Some(v) => v,
        None => KV_USER_DEFINED_I32,
    }
}

/// Map `(map_sys, zone)` to a `GeoTIFF` `ProjectionGeoKey` code (`GTIFMapSysToProj`).
///
/// Returns `32767` (`KV_USER_DEFINED`) when `map_sys` is not one of [`MAPSYS_UTM_NORTH`],
/// [`MAPSYS_UTM_SOUTH`], [`MAPSYS_STATE_PLANE_27`], or [`MAPSYS_STATE_PLANE_83`].
#[must_use]
pub fn gtif_map_sys_to_proj(map_sys: i32, zone: i32) -> i32 {
    match map_sys {
        MAPSYS_UTM_NORTH => checked_zone_offset(16000, zone),
        MAPSYS_UTM_SOUTH => checked_zone_offset(16100, zone),
        MAPSYS_STATE_PLANE_27 => {
            if zone == 4100 {
                15302
            } else {
                checked_zone_offset(10000, zone)
            }
        }
        MAPSYS_STATE_PLANE_83 => {
            if zone == 1601 {
                15303
            } else {
                checked_zone_offset(10030, zone)
            }
        }
        _ => KV_USER_DEFINED_I32,
    }
}

/// Map `(map_sys, datum, zone)` to an EPSG or `GeoTIFF` PCS code (`GTIFMapSysToPCS`).
///
/// For State Plane (`-9003`, `-9004`), `datum` is ignored in `libgeotiff` compatibility mode and
/// the returned code is looked up from [`gtif_map_sys_to_proj`] via the State Plane EPSG table,
/// falling back to the `10000`-series projection code. Returns `32767` if unmapped.
#[must_use]
pub fn gtif_map_sys_to_pcs(map_sys: i32, datum: i32, zone: i32) -> i32 {
    match map_sys {
        MAPSYS_UTM_NORTH => match datum {
            DATUM_NAD27 => checked_zone_offset(26700, zone),
            DATUM_NAD83 => checked_zone_offset(26900, zone),
            DATUM_WGS72 => checked_zone_offset(32200, zone),
            DATUM_WGS72BE => checked_zone_offset(32400, zone),
            DATUM_WGS84 => checked_zone_offset(32600, zone),
            _ => KV_USER_DEFINED_I32,
        },
        MAPSYS_UTM_SOUTH => match datum {
            DATUM_WGS72 => checked_zone_offset(32300, zone),
            DATUM_WGS72BE => checked_zone_offset(32500, zone),
            DATUM_WGS84 => checked_zone_offset(32700, zone),
            _ => KV_USER_DEFINED_I32,
        },
        MAPSYS_STATE_PLANE_27 | MAPSYS_STATE_PLANE_83 => {
            let proj = gtif_map_sys_to_proj(map_sys, zone);
            if proj == KV_USER_DEFINED_I32 {
                return KV_USER_DEFINED_I32;
            }
            let offset = proj - 10000;
            if let Ok(idx) = STATE_PLANE_PCS_TABLE.binary_search_by_key(&offset, |&(k, _)| k) {
                STATE_PLANE_PCS_TABLE[idx].1
            } else {
                proj
            }
        }
        _ => KV_USER_DEFINED_I32,
    }
}

/// Decode an EPSG or `GeoTIFF` PCS code into `(map_sys, datum, zone)` (`GTIFPCSToMapSys`).
///
/// Returns `(32767, 32767, 32767)` when `pcs_code` does not belong to UTM or State Plane.
#[must_use]
pub fn gtif_pcs_to_map_sys(pcs_code: i32) -> (i32, i32, i32) {
    match pcs_code {
        // NAD27 UTM N zones 3..=22
        26703..=26722 => (MAPSYS_UTM_NORTH, DATUM_NAD27, pcs_code - 26700),
        // NAD83 UTM N zones 3..=23
        26903..=26923 => (MAPSYS_UTM_NORTH, DATUM_NAD83, pcs_code - 26900),
        // SAD69 UTM N/S (datum left User-Defined in libgeotiff 1.7.4)
        29118..=29122 => (MAPSYS_UTM_NORTH, KV_USER_DEFINED_I32, pcs_code - 29100),
        29177..=29185 => (MAPSYS_UTM_SOUTH, KV_USER_DEFINED_I32, pcs_code - 29160),
        // WGS 72 / WGS 72BE / WGS 84 UTM N/S zones 1..=60
        32201..=32260 => (MAPSYS_UTM_NORTH, DATUM_WGS72, pcs_code - 32200),
        32301..=32360 => (MAPSYS_UTM_SOUTH, DATUM_WGS72, pcs_code - 32300),
        32401..=32460 => (MAPSYS_UTM_NORTH, DATUM_WGS72BE, pcs_code - 32400),
        32501..=32560 => (MAPSYS_UTM_SOUTH, DATUM_WGS72BE, pcs_code - 32500),
        32601..=32660 => (MAPSYS_UTM_NORTH, DATUM_WGS84, pcs_code - 32600),
        32701..=32760 => (MAPSYS_UTM_SOUTH, DATUM_WGS84, pcs_code - 32700),
        // GeoTIFF 10000..=15900 pseudo-PCS State Plane range
        10000..=15900 => {
            let offset = pcs_code - 10000;
            if offset % 100 >= 30 && pcs_code < 15900 {
                (MAPSYS_STATE_PLANE_83, DATUM_NAD83, offset - 30)
            } else {
                (MAPSYS_STATE_PLANE_27, DATUM_NAD27, offset)
            }
        }
        // Standard EPSG State Plane codes (search in reverse so 2204 resolves to 5302)
        _ => {
            if let Some(&(offset, _)) = STATE_PLANE_PCS_TABLE
                .iter()
                .rev()
                .find(|&&(_, p)| p == pcs_code)
            {
                if offset % 100 >= 30 {
                    (MAPSYS_STATE_PLANE_83, DATUM_NAD83, offset - 30)
                } else {
                    (MAPSYS_STATE_PLANE_27, DATUM_NAD27, offset)
                }
            } else {
                (
                    KV_USER_DEFINED_I32,
                    KV_USER_DEFINED_I32,
                    KV_USER_DEFINED_I32,
                )
            }
        }
    }
}

/// Decode a `GeoTIFF` `ProjectionGeoKey` code into `(map_sys, zone)` (`GTIFProjToMapSys`).
///
/// Returns `(32767, 32767)` if `proj_code` is not a standard UTM or State Plane projection code.
#[must_use]
pub fn gtif_proj_to_map_sys(proj_code: i32) -> (i32, i32) {
    match proj_code {
        16001..=16060 => (MAPSYS_UTM_NORTH, proj_code - 16000),
        16101..=16160 => (MAPSYS_UTM_SOUTH, proj_code - 16100),
        10101..=15299 => {
            let offset = proj_code - 10000;
            if offset % 100 >= 30 {
                (MAPSYS_STATE_PLANE_83, offset - 30)
            } else {
                (MAPSYS_STATE_PLANE_27, offset)
            }
        }
        _ => (KV_USER_DEFINED_I32, KV_USER_DEFINED_I32),
    }
}
