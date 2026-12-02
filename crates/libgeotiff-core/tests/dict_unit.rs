// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Unit and edge-case tests covering dictionary lookups, `GTIFPrint`, and `GTIFImport`
//! error paths.

use std::fmt::Write as _;

use libgeotiff_core::dict::{
    BASE_GEO_KEY, END_GEO_KEY, EpsgDomain, GeoKeyEntry, GeoKeyValue, GeoTiffImportError,
    GeoTiffMetadata, GeoTiffVersion, KV_UNDEFINED, KV_USER_DEFINED, PRIVATE_BASE_GEO_KEY,
    RESERVED_END_GEO_KEY, TagType, epsg_domain_for_key, format_g15, gtif_import, gtif_import_lines,
    gtif_print, gtif_print_to, gtif_print_with_resolver, key_code, key_ids, key_name, key_name_ex,
    tag_code, tag_name, tiff_tags, type_code, type_name, value_code, value_name, value_name_ex,
};

#[test]
fn constants_and_types_sanity() {
    assert_eq!(BASE_GEO_KEY, 1024);
    assert_eq!(RESERVED_END_GEO_KEY, 32767);
    assert_eq!(PRIVATE_BASE_GEO_KEY, 32768);
    assert_eq!(END_GEO_KEY, 65535);
    assert_eq!(KV_UNDEFINED, 0);
    assert_eq!(KV_USER_DEFINED, 32767);
    assert_eq!(tiff_tags::TIFFTAG_JPL_CARTO_IFD, 34263);

    assert_eq!(GeoTiffVersion::default(), GeoTiffVersion::GEOTIFF_1_0);
    assert!(!GeoTiffVersion::GEOTIFF_1_0.is_v1_1());
    assert!(GeoTiffVersion::GEOTIFF_1_1.is_v1_1());
    assert!(GeoTiffVersion::new(1, 2, 0).is_v1_1());
    assert!(GeoTiffVersion::new(2, 0, 0).is_v1_1());

    for raw in 1..=11 {
        let tt = TagType::from_i32(raw).expect("valid TagType");
        assert_eq!(tt.as_i32(), raw);
        assert_eq!(type_code(&type_name(raw)), raw);
    }
    assert_eq!(TagType::from_i32(0), None);
    assert_eq!(TagType::from_i32(12), None);
    assert_eq!(type_name(12), "Unknown-12");
    assert_eq!(type_code("Unknown-12"), 12);
    assert_eq!(type_code("NoSuchType"), -1);
}

#[test]
fn epsg_domains_and_value_name_ex_resolver() {
    assert_eq!(
        epsg_domain_for_key(key_ids::GeographicTypeGeoKey),
        Some(EpsgDomain::Crs)
    );
    assert_eq!(
        epsg_domain_for_key(key_ids::GeogGeodeticDatumGeoKey),
        Some(EpsgDomain::Datum)
    );
    assert_eq!(
        epsg_domain_for_key(key_ids::GeogPrimeMeridianGeoKey),
        Some(EpsgDomain::PrimeMeridian)
    );
    assert_eq!(
        epsg_domain_for_key(key_ids::GeogEllipsoidGeoKey),
        Some(EpsgDomain::Ellipsoid)
    );
    assert_eq!(
        epsg_domain_for_key(key_ids::VerticalUnitsGeoKey),
        Some(EpsgDomain::UnitOfMeasure)
    );
    assert_eq!(
        epsg_domain_for_key(key_ids::ProjectionGeoKey),
        Some(EpsgDomain::CoordinateOperation)
    );
    assert_eq!(epsg_domain_for_key(key_ids::GTCitationGeoKey), None);

    let resolver = |domain: EpsgDomain, code: i32| -> Option<String> {
        match (domain, code) {
            (EpsgDomain::Crs, 3857) => Some(String::from("WGS 84 / Pseudo-Mercator")),
            (EpsgDomain::Crs, 4326) => Some(String::from("WGS 84")),
            _ => None,
        }
    };

    // In v1.0, static table wins for 4326, resolver kicks in for 3857, Unknown for 99999.
    assert_eq!(
        value_name_ex(
            GeoTiffVersion::GEOTIFF_1_0,
            key_ids::GeographicTypeGeoKey,
            4326,
            Some(&resolver)
        ),
        "GCS_WGS_84"
    );
    assert_eq!(
        value_name_ex(
            GeoTiffVersion::GEOTIFF_1_0,
            key_ids::ProjectedCSTypeGeoKey,
            3857,
            Some(&resolver)
        ),
        "Code-3857 (WGS 84 / Pseudo-Mercator)"
    );
    assert_eq!(
        value_name_ex(
            GeoTiffVersion::GEOTIFF_1_0,
            key_ids::ProjectedCSTypeGeoKey,
            99999,
            Some(&resolver)
        ),
        "Unknown-99999"
    );

    // In v1.1, legacy static tables are bypassed in favor of resolver.
    assert_eq!(
        value_name_ex(
            GeoTiffVersion::GEOTIFF_1_1,
            key_ids::GeographicTypeGeoKey,
            4326,
            Some(&resolver)
        ),
        "Code-4326 (WGS 84)"
    );
    assert_eq!(
        value_name_ex(
            GeoTiffVersion::GEOTIFF_1_1,
            key_ids::GeographicTypeGeoKey,
            4326,
            None
        ),
        "Unknown-4326"
    );
    assert_eq!(
        value_name_ex(
            GeoTiffVersion::GEOTIFF_1_1,
            key_ids::GTCitationGeoKey,
            42,
            Some(&resolver)
        ),
        "Unknown-42"
    );
    // OGC 1.1 preserves GeoTIFF-native VertCS_* ellipsoidal codes (5001..=5033) when resolver returns None
    assert_eq!(
        value_name_ex(
            GeoTiffVersion::GEOTIFF_1_1,
            key_ids::VerticalCSTypeGeoKey,
            5030,
            None
        ),
        "VertCS_WGS_84_ellipsoid"
    );
    assert_eq!(
        value_name_ex(
            GeoTiffVersion::GEOTIFF_1_1,
            key_ids::VerticalCSTypeGeoKey,
            5103,
            None
        ),
        "Unknown-5103"
    );

    // Key name Ex and code parsing checks.
    assert_eq!(
        key_name(key_ids::CoordinateEpochGeoKey),
        "CoordinateEpochGeoKey"
    );
    assert_eq!(
        key_name_ex(GeoTiffVersion::GEOTIFF_1_1, key_ids::CoordinateEpochGeoKey),
        "Unknown-5120"
    );
    assert_eq!(
        value_name(key_ids::GTModelTypeGeoKey, 1),
        "ModelTypeProjected"
    );
    assert_eq!(key_code("Unknown-2147483648"), -1);
    assert_eq!(key_code("Unknown--2147483648"), i32::MIN);
    assert_eq!(
        value_code(key_ids::GTModelTypeGeoKey, "Unknown--99999999999"),
        -1
    );
    assert_eq!(
        tag_name(i32::from(tiff_tags::TIFFTAG_INTERGRAPH_MATRIX)),
        "Unknown-33920"
    );
    assert_eq!(
        tag_name(i32::from(tiff_tags::TIFFTAG_GEOKEYDIRECTORY)),
        "Unknown-34735"
    );
    assert_eq!(tag_code("IntergraphMatrixTag"), 34264);
}

#[test]
fn format_g15_and_print_variants() {
    assert_eq!(format_g15(f64::NAN), "nan");
    assert_eq!(format_g15(f64::INFINITY), "inf");
    assert_eq!(format_g15(f64::NEG_INFINITY), "-inf");
    assert_eq!(format_g15(0.0), "0");
    assert_eq!(format_g15(-0.0), "-0");
    assert_eq!(format_g15(1e-5), "1e-05");
    assert_eq!(format_g15(1e-4), "0.0001");
    assert_eq!(format_g15(9.999_999_999_999_999e14), "1e+15");
    assert_eq!(format_g15(1e14), "100000000000000");
    assert_eq!(format_g15(-1.5e-6), "-1.5e-06");
    assert_eq!(format_g15(123.45), "123.45");

    // Empty tag slices are omitted, non-standard keys print corrupted marker, set_key upserts.
    let mut meta = GeoTiffMetadata {
        tiepoints: Some(vec![]),
        pixel_scale: Some(vec![]),
        transformation: Some(vec![]),
        ..GeoTiffMetadata::default()
    };
    meta.set_key(GeoKeyEntry::short(key_ids::GTModelTypeGeoKey, 2));
    meta.set_key(GeoKeyEntry::short(key_ids::GTModelTypeGeoKey, 1));
    meta.set_key(GeoKeyEntry::double(key_ids::GeogTOWGS84GeoKey, vec![]));
    meta.set_key(GeoKeyEntry {
        key: 33001,
        value: GeoKeyValue::Other {
            tag_type: TagType::Long,
            count: 2,
        },
    });
    meta.set_key(GeoKeyEntry::ascii(key_ids::GTCitationGeoKey, ""));

    let mut buf = String::new();
    gtif_print_to(&meta, &mut buf, None).expect("write to String");
    assert!(buf.contains("GTModelTypeGeoKey (Short,1): ModelTypeProjected"));
    assert!(buf.contains("GeogTOWGS84GeoKey (Double,0): ****Corrupted data****"));
    assert!(buf.contains("Unknown-33001 (Long,2): ****Corrupted data****"));
    assert!(buf.contains("GTCitationGeoKey (Ascii,1): \"\""));
    assert!(!buf.contains("ModelTiepointTag"));

    // Write failure propagates cleanly across every write site in `gtif_print_to`.
    let rich_meta = GeoTiffMetadata {
        version: GeoTiffVersion::GEOTIFF_1_0,
        tiepoints: Some(vec![0.0, 0.0, 0.0, 1.0, 2.0, 3.0]),
        pixel_scale: Some(vec![10.0, 10.0, 0.0]),
        transformation: Some(vec![1.0; 16]),
        keys: vec![
            GeoKeyEntry::short(key_ids::GTModelTypeGeoKey, 1),
            GeoKeyEntry {
                key: 33000,
                value: GeoKeyValue::Short(vec![1, 2]),
            },
            GeoKeyEntry::double(key_ids::GeogTOWGS84GeoKey, vec![1.0, 2.0, 3.0, 4.0]),
            GeoKeyEntry::double(key_ids::GeogSemiMajorAxisGeoKey, vec![]),
            GeoKeyEntry::ascii(key_ids::GTCitationGeoKey, "hi"),
            GeoKeyEntry {
                key: 33001,
                value: GeoKeyValue::Other {
                    tag_type: TagType::Long,
                    count: 2,
                },
            },
        ],
    };
    let mut saw_err = false;
    let mut saw_ok = false;
    for limit in 0..=2000 {
        let mut sink = CountingFailWriter { remaining: limit };
        if gtif_print_to(&rich_meta, &mut sink, None).is_err() {
            saw_err = true;
        } else {
            saw_ok = true;
            break;
        }
    }
    assert!(saw_err && saw_ok);

    // Helper gtif_print_with_resolver works with None.
    assert_eq!(gtif_print_with_resolver(&meta, None), gtif_print(&meta));
}

struct CountingFailWriter {
    remaining: usize,
}

impl core::fmt::Write for CountingFailWriter {
    fn write_str(&mut self, _s: &str) -> core::fmt::Result {
        if self.remaining == 0 {
            Err(core::fmt::Error)
        } else {
            self.remaining -= 1;
            Ok(())
        }
    }
}

type ErrorPred = fn(&GeoTiffImportError) -> bool;

#[test]
fn gtif_import_valid_edge_cases() {
    // CRLF line endings, blank lines, Ascii count 0 for empty string, multiline doubles,
    // numeric Short via Unknown-<n>, Code-<id> (<desc>), and IntergraphMatrixTag.
    let crlf_text = concat!(
        "\r\n",
        "Geotiff_Information:\r\n",
        "   Version: 1\r\n",
        "   Key_Revision: 1.1\r\n",
        "\r\n",
        "   Tagged_Information:\r\n",
        "      IntergraphMatrixTag (2,2):\r\n",
        "         1 0\r\n",
        "         0 1\r\n",
        "      End_Of_Tags.\r\n",
        "   Keyed_Information:\r\n",
        "      GTModelTypeGeoKey (Short,1): ModelTypeProjected\r\n",
        "      GeodeticCitationGeoKey (Ascii,0): \"\"\r\n",
        "      GeodeticCitationGeoKey (Ascii,4): \"WGS\"\r\n",
        "      ProjectedCRSGeoKey (Short,1): Code-32610 (WGS 84 / UTM zone 10N)\r\n",
        "      GeogTOWGS84GeoKey (Double,4): 1 2\r\n",
        "         3 4\r\n",
        "      Unknown-33005 (Short,1): Unknown-77\r\n",
        "      End_Of_Keys.\r\n",
        "   End_Of_Geotiff.\r\n",
    );
    let parsed = gtif_import(crlf_text).expect("valid CRLF GeoTIFF text");
    assert_eq!(parsed.version, GeoTiffVersion::GEOTIFF_1_1);
    assert_eq!(parsed.transformation, Some(vec![1.0, 0.0, 0.0, 1.0]));
    assert_eq!(parsed.keys.len(), 5);

    // Also test gtif_import_lines directly.
    let lines = [
        "Geotiff_Information:",
        "Version: 1",
        "Key_Revision: 1.0",
        "Tagged_Information:",
        "End_Of_Tags.",
        "Keyed_Information:",
        "End_Of_Keys.",
        "End_Of_Geotiff.",
    ];
    let from_iter = gtif_import_lines(lines).expect("import from line iterator");
    assert!(from_iter.keys.is_empty());
}

#[test]
fn gtif_import_malformed_errors_and_display() {
    let cases: &[(&str, ErrorPred)] = &[
        ("   \n  \r\n", |e| {
            matches!(e, GeoTiffImportError::EmptyInput)
        }),
        ("WrongHeader:", |e| {
            matches!(e, GeoTiffImportError::MissingHeader { .. })
        }),
        ("Geotiff_Information:", |e| {
            matches!(e, GeoTiffImportError::UnexpectedEof { .. })
        }),
        ("Geotiff_Information:\nNotVersion: 1", |e| {
            matches!(e, GeoTiffImportError::InvalidVersion { .. })
        }),
        ("Geotiff_Information:\nVersion: x", |e| {
            matches!(e, GeoTiffImportError::InvalidVersion { .. })
        }),
        ("Geotiff_Information:\nVersion: 2", |e| {
            matches!(e, GeoTiffImportError::InvalidVersion { .. })
        }),
        ("Geotiff_Information:\nVersion: 1", |e| {
            matches!(e, GeoTiffImportError::UnexpectedEof { .. })
        }),
        ("Geotiff_Information:\nVersion: 1\nBadRev: 1.0", |e| {
            matches!(e, GeoTiffImportError::InvalidVersion { .. })
        }),
        ("Geotiff_Information:\nVersion: 1\nKey_Revision: 1", |e| {
            matches!(e, GeoTiffImportError::InvalidVersion { .. })
        }),
        ("Geotiff_Information:\nVersion: 1\nKey_Revision: x.0", |e| {
            matches!(e, GeoTiffImportError::InvalidVersion { .. })
        }),
        ("Geotiff_Information:\nVersion: 1\nKey_Revision: 1.y", |e| {
            matches!(e, GeoTiffImportError::InvalidVersion { .. })
        }),
        ("Geotiff_Information:\nVersion: 1\nKey_Revision: 1.0", |e| {
            matches!(e, GeoTiffImportError::UnexpectedEof { .. })
        }),
        (
            "Geotiff_Information:\nVersion: 1\nKey_Revision: 1.0\nKeyed_Information:",
            |e| matches!(e, GeoTiffImportError::InvalidSection { .. }),
        ),
        (
            "Geotiff_Information:\nVersion: 1\nKey_Revision: 1.0\nTagged_Information:",
            |e| matches!(e, GeoTiffImportError::UnexpectedEof { .. }),
        ),
        (
            "Geotiff_Information:\nVersion: 1\nKey_Revision: 1.0\nTagged_Information:\nBadTag",
            |e| matches!(e, GeoTiffImportError::InvalidTagHeader { .. }),
        ),
        (
            "Geotiff_Information:\nVersion: 1\nKey_Revision: 1.0\nTagged_Information:\nModelPixelScaleTag (1,3",
            |e| matches!(e, GeoTiffImportError::InvalidTagHeader { .. }),
        ),
        (
            "Geotiff_Information:\nVersion: 1\nKey_Revision: 1.0\nTagged_Information:\nModelPixelScaleTag (1,3): extra",
            |e| matches!(e, GeoTiffImportError::InvalidTagHeader { .. }),
        ),
        (
            "Geotiff_Information:\nVersion: 1\nKey_Revision: 1.0\nTagged_Information:\nUnknown-123 (1,3):",
            |e| matches!(e, GeoTiffImportError::UnknownTag { .. }),
        ),
        (
            "Geotiff_Information:\nVersion: 1\nKey_Revision: 1.0\nTagged_Information:\nModelPixelScaleTag (1):",
            |e| matches!(e, GeoTiffImportError::InvalidTagHeader { .. }),
        ),
        (
            "Geotiff_Information:\nVersion: 1\nKey_Revision: 1.0\nTagged_Information:\nModelPixelScaleTag (x,3):",
            |e| matches!(e, GeoTiffImportError::InvalidTagHeader { .. }),
        ),
        (
            "Geotiff_Information:\nVersion: 1\nKey_Revision: 1.0\nTagged_Information:\nModelPixelScaleTag (1,y):",
            |e| matches!(e, GeoTiffImportError::InvalidTagHeader { .. }),
        ),
        (
            "Geotiff_Information:\nVersion: 1\nKey_Revision: 1.0\nTagged_Information:\nModelPixelScaleTag (1,0):",
            |e| matches!(e, GeoTiffImportError::InvalidTagHeader { .. }),
        ),
        (
            "Geotiff_Information:\nVersion: 1\nKey_Revision: 1.0\nTagged_Information:\nModelPixelScaleTag (1000000,2):",
            |e| matches!(e, GeoTiffImportError::InvalidTagHeader { .. }),
        ),
        (
            "Geotiff_Information:\nVersion: 1\nKey_Revision: 1.0\nTagged_Information:\nModelPixelScaleTag (1,3):",
            |e| matches!(e, GeoTiffImportError::UnexpectedEof { .. }),
        ),
        (
            "Geotiff_Information:\nVersion: 1\nKey_Revision: 1.0\nTagged_Information:\nModelPixelScaleTag (1,3):\n1 2\nEnd_Of_Tags.",
            |e| matches!(e, GeoTiffImportError::InvalidTagData { .. }),
        ),
        (
            "Geotiff_Information:\nVersion: 1\nKey_Revision: 1.0\nTagged_Information:\nModelPixelScaleTag (1,3):\n1 abc 3",
            |e| matches!(e, GeoTiffImportError::InvalidTagData { .. }),
        ),
        (
            "Geotiff_Information:\nVersion: 1\nKey_Revision: 1.0\nTagged_Information:\nModelPixelScaleTag (1,3):\n1 2 3 4\nEnd_Of_Tags.",
            |e| matches!(e, GeoTiffImportError::InvalidTagData { .. }),
        ),
        (
            "Geotiff_Information:\nVersion: 1\nKey_Revision: 1.0\nTagged_Information:\nEnd_Of_Tags.",
            |e| matches!(e, GeoTiffImportError::UnexpectedEof { .. }),
        ),
        (
            "Geotiff_Information:\nVersion: 1\nKey_Revision: 1.0\nTagged_Information:\nEnd_Of_Tags.\nWrongSection:",
            |e| matches!(e, GeoTiffImportError::InvalidSection { .. }),
        ),
        (
            "Geotiff_Information:\nVersion: 1\nKey_Revision: 1.0\nTagged_Information:\nEnd_Of_Tags.\nKeyed_Information:",
            |e| matches!(e, GeoTiffImportError::UnexpectedEof { .. }),
        ),
        (
            "Geotiff_Information:\nVersion: 1\nKey_Revision: 1.0\nTagged_Information:\nEnd_Of_Tags.\nKeyed_Information:\nNoParen",
            |e| matches!(e, GeoTiffImportError::InvalidKeyHeader { .. }),
        ),
        (
            "Geotiff_Information:\nVersion: 1\nKey_Revision: 1.0\nTagged_Information:\nEnd_Of_Tags.\nKeyed_Information:\nGTModelTypeGeoKey (Short,1",
            |e| matches!(e, GeoTiffImportError::InvalidKeyHeader { .. }),
        ),
        (
            "Geotiff_Information:\nVersion: 1\nKey_Revision: 1.0\nTagged_Information:\nEnd_Of_Tags.\nKeyed_Information:\nNoSuchKey (Short,1): 1",
            |e| matches!(e, GeoTiffImportError::UnknownKey { .. }),
        ),
        (
            "Geotiff_Information:\nVersion: 1\nKey_Revision: 1.0\nTagged_Information:\nEnd_Of_Tags.\nKeyed_Information:\nGTModelTypeGeoKey (Short, ): 1",
            |e| matches!(e, GeoTiffImportError::InvalidKeyHeader { .. }),
        ),
        (
            "Geotiff_Information:\nVersion: 1\nKey_Revision: 1.0\nTagged_Information:\nEnd_Of_Tags.\nKeyed_Information:\nGTModelTypeGeoKey (Short,x): 1",
            |e| matches!(e, GeoTiffImportError::InvalidKeyCount { .. }),
        ),
        (
            "Geotiff_Information:\nVersion: 1\nKey_Revision: 1.0\nTagged_Information:\nEnd_Of_Tags.\nKeyed_Information:\nGTModelTypeGeoKey (Short,70000): 1",
            |e| matches!(e, GeoTiffImportError::InvalidKeyCount { .. }),
        ),
        (
            "Geotiff_Information:\nVersion: 1\nKey_Revision: 1.0\nTagged_Information:\nEnd_Of_Tags.\nKeyed_Information:\nGTModelTypeGeoKey (BadType,1): 1",
            |e| matches!(e, GeoTiffImportError::UnsupportedKeyType { .. }),
        ),
        (
            "Geotiff_Information:\nVersion: 1\nKey_Revision: 1.0\nTagged_Information:\nEnd_Of_Tags.\nKeyed_Information:\nGTModelTypeGeoKey (Byte,1): 1",
            |e| matches!(e, GeoTiffImportError::UnsupportedKeyType { .. }),
        ),
        (
            "Geotiff_Information:\nVersion: 1\nKey_Revision: 1.0\nTagged_Information:\nEnd_Of_Tags.\nKeyed_Information:\nGTModelTypeGeoKey (Short,2): 1",
            |e| matches!(e, GeoTiffImportError::InvalidKeyCount { .. }),
        ),
        (
            "Geotiff_Information:\nVersion: 1\nKey_Revision: 1.0\nTagged_Information:\nEnd_Of_Tags.\nKeyed_Information:\nGTModelTypeGeoKey (Short,1): BadVal",
            |e| matches!(e, GeoTiffImportError::InvalidKeyValue { .. }),
        ),
        (
            "Geotiff_Information:\nVersion: 1\nKey_Revision: 1.0\nTagged_Information:\nEnd_Of_Tags.\nKeyed_Information:\nGeogTOWGS84GeoKey (Double,0): ",
            |e| matches!(e, GeoTiffImportError::InvalidKeyCount { .. }),
        ),
        (
            "Geotiff_Information:\nVersion: 1\nKey_Revision: 1.0\nTagged_Information:\nEnd_Of_Tags.\nKeyed_Information:\nGeogTOWGS84GeoKey (Double,2): 1 nope",
            |e| matches!(e, GeoTiffImportError::InvalidKeyValue { .. }),
        ),
        (
            "Geotiff_Information:\nVersion: 1\nKey_Revision: 1.0\nTagged_Information:\nEnd_Of_Tags.\nKeyed_Information:\nGeogTOWGS84GeoKey (Double,2): 1",
            |e| matches!(e, GeoTiffImportError::UnexpectedEof { .. }),
        ),
        (
            "Geotiff_Information:\nVersion: 1\nKey_Revision: 1.0\nTagged_Information:\nEnd_Of_Tags.\nKeyed_Information:\nGeogTOWGS84GeoKey (Double,2): 1\nEnd_Of_Keys.",
            |e| matches!(e, GeoTiffImportError::InvalidKeyValue { .. }),
        ),
        (
            "Geotiff_Information:\nVersion: 1\nKey_Revision: 1.0\nTagged_Information:\nEnd_Of_Tags.\nKeyed_Information:\nGeogTOWGS84GeoKey (Double,2): 1\nnope",
            |e| matches!(e, GeoTiffImportError::InvalidKeyValue { .. }),
        ),
        (
            "Geotiff_Information:\nVersion: 1\nKey_Revision: 1.0\nTagged_Information:\nEnd_Of_Tags.\nKeyed_Information:\nGeogTOWGS84GeoKey (Double,2): 1 2 3",
            |e| matches!(e, GeoTiffImportError::InvalidKeyValue { .. }),
        ),
        (
            "Geotiff_Information:\nVersion: 1\nKey_Revision: 1.0\nTagged_Information:\nEnd_Of_Tags.\nKeyed_Information:\nGTCitationGeoKey (Ascii,5): unquoted",
            |e| matches!(e, GeoTiffImportError::InvalidKeyValue { .. }),
        ),
        (
            "Geotiff_Information:\nVersion: 1\nKey_Revision: 1.0\nTagged_Information:\nEnd_Of_Tags.\nKeyed_Information:\nGTCitationGeoKey (Ascii,10): \"hi\"",
            |e| matches!(e, GeoTiffImportError::InvalidKeyCount { .. }),
        ),
        (
            "Geotiff_Information:\nVersion: 1\nKey_Revision: 1.0\nTagged_Information:\nEnd_Of_Tags.\nKeyed_Information:\nEnd_Of_Keys.",
            |e| matches!(e, GeoTiffImportError::UnexpectedEof { .. }),
        ),
        (
            "Geotiff_Information:\nVersion: 1\nKey_Revision: 1.0\nTagged_Information:\nEnd_Of_Tags.\nKeyed_Information:\nEnd_Of_Keys.\nTrailing",
            |e| matches!(e, GeoTiffImportError::InvalidSection { .. }),
        ),
    ];

    for (idx, &(input, pred)) in cases.iter().enumerate() {
        let err = gtif_import(input).expect_err(&format!("case {idx} should fail"));
        assert!(pred(&err), "case {idx} produced unexpected error: {err:?}");
        let mut msg = String::new();
        write!(&mut msg, "{err}").unwrap();
        assert!(!msg.is_empty());
        let _: &dyn std::error::Error = &err;
    }

    // Continuation-line Double overflow + excess key count + streaming line limit
    let cont_excess = "Geotiff_Information:\nVersion: 1\nKey_Revision: 1.0\nTagged_Information:\nEnd_Of_Tags.\nKeyed_Information:\nGeogTOWGS84GeoKey (Double,3): 1\n2 3 4\nEnd_Of_Keys.\nEnd_Of_Geotiff.";
    assert!(matches!(
        gtif_import(cont_excess),
        Err(GeoTiffImportError::InvalidKeyValue { .. })
    ));

    let mut too_many_keys = String::from(
        "Geotiff_Information:\nVersion: 1\nKey_Revision: 1.0\nTagged_Information:\nEnd_Of_Tags.\nKeyed_Information:\n",
    );
    for i in 0..1025u16 {
        writeln!(too_many_keys, "Unknown-{} (Short,1): Unknown-1", 40000 + i).unwrap();
    }
    too_many_keys.push_str("End_Of_Keys.\nEnd_Of_Geotiff.");
    assert!(matches!(
        gtif_import(&too_many_keys),
        Err(GeoTiffImportError::InvalidKeyCount { .. })
    ));

    assert!(matches!(
        gtif_import_lines(std::iter::repeat_n("", 1_100_005)),
        Err(GeoTiffImportError::InvalidSection { .. })
    ));
}

#[test]
fn vertical_cs_ellipsoidal_precedes_epsg_resolver_under_v1_1() {
    let resolver = |domain: EpsgDomain, code: i32| -> Option<String> {
        assert_eq!(domain, EpsgDomain::Crs);
        match code {
            5011 => Some("PTRA08".to_owned()),
            5018 => Some("Lisbon / Portuguese Grid New".to_owned()),
            5103 => Some("NAVD88 height".to_owned()),
            _ => None,
        }
    };

    for (code, expected) in [
        (5011, "VertCS_Clarke_1880_IGN_ellipsoid"),
        (5012, "VertCS_Clarke_1880_RGS_ellipsoid"),
        (5013, "VertCS_Clarke_1880_Arc_ellipsoid"),
        (5014, "VertCS_Clarke_1880_SGA_1922_ellipsoid"),
        (5015, "VertCS_Everest_1830_1937_Adjustment_ellipsoid"),
        (5016, "VertCS_Everest_1830_1967_Definition_ellipsoid"),
        (5018, "VertCS_Everest_1830_Modified_ellipsoid"),
    ] {
        assert_eq!(
            value_name_ex(
                GeoTiffVersion::GEOTIFF_1_1,
                key_ids::VerticalCSTypeGeoKey,
                code,
                Some(&resolver),
            ),
            expected
        );
    }

    assert_eq!(
        value_name_ex(
            GeoTiffVersion::GEOTIFF_1_1,
            key_ids::VerticalCSTypeGeoKey,
            5103,
            Some(&resolver),
        ),
        "Code-5103 (NAVD88 height)"
    );
}
