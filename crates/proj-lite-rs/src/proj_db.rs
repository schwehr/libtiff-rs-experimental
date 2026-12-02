// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Read-only adapter over runtime PROJ `proj.db` (`SQLite3` B-tree queries via `sqlite3-readonly-rs`).

use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap};
use std::fmt;
use std::path::{Path, PathBuf};

use sqlite3_readonly_rs::{Query, Row, SqliteDb, Value};

use crate::ProjLiteError;
use crate::uom::{UnitCategory, UomInfo};

/// Key metadata entries extracted from the `proj.db` `metadata` table.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DbMetadata {
    /// Database layout major version (`DATABASE.LAYOUT.VERSION.MAJOR`).
    pub layout_major: Option<String>,
    /// Database layout minor version (`DATABASE.LAYOUT.VERSION.MINOR`).
    pub layout_minor: Option<String>,
    /// Bundled EPSG dataset version (`EPSG.VERSION`).
    pub epsg_version: Option<String>,
    /// PROJ software version that generated this database (`PROJ.VERSION`).
    pub proj_version: Option<String>,
    /// Full key/value map from `metadata`.
    pub entries: HashMap<String, String>,
}

/// Ellipsoid record from `proj.db`.
#[derive(Debug, Clone, PartialEq)]
pub struct DbEllipsoid {
    /// Authority name.
    pub auth_name: String,
    /// Authority code.
    pub code: String,
    /// Ellipsoid name.
    pub name: String,
    /// Celestial body name (e.g. `"Earth"`).
    pub celestial_body: String,
    /// Semi-major axis in raw `uom` units.
    pub semi_major_axis: f64,
    /// UOM authority name for axes.
    pub uom_auth_name: String,
    /// UOM code for axes.
    pub uom_code: String,
    /// Inverse flattening (`None` if defined by `semi_minor_axis`).
    pub inv_flattening: Option<f64>,
    /// Semi-minor axis in raw `uom` units (`None` if defined by `inv_flattening`).
    pub semi_minor_axis: Option<f64>,
    /// Whether this record is deprecated.
    pub deprecated: bool,
}

/// Prime meridian record from `proj.db`.
#[derive(Debug, Clone, PartialEq)]
pub struct DbPrimeMeridian {
    /// Authority name.
    pub auth_name: String,
    /// Authority code.
    pub code: String,
    /// Prime meridian name.
    pub name: String,
    /// Longitude relative to Greenwich in `(uom_auth_name, uom_code)` units.
    pub longitude: f64,
    /// Angular UOM authority name.
    pub uom_auth_name: String,
    /// Angular UOM code.
    pub uom_code: String,
    /// Whether this record is deprecated.
    pub deprecated: bool,
}

/// Geodetic datum record from `proj.db`.
#[derive(Debug, Clone, PartialEq)]
pub struct DbGeodeticDatum {
    /// Authority name.
    pub auth_name: String,
    /// Authority code.
    pub code: String,
    /// Datum name (note: datum ensembles in `proj.db` retain `" ensemble"` suffix here).
    pub name: String,
    /// Referenced ellipsoid authority.
    pub ellipsoid_auth_name: String,
    /// Referenced ellipsoid code.
    pub ellipsoid_code: String,
    /// Referenced prime meridian authority.
    pub prime_meridian_auth_name: String,
    /// Referenced prime meridian code.
    pub prime_meridian_code: String,
    /// Ensemble accuracy if this record represents a datum ensemble.
    pub ensemble_accuracy: Option<f64>,
    /// Whether this record is deprecated.
    pub deprecated: bool,
}

/// Vertical datum record from `proj.db`.
#[derive(Debug, Clone, PartialEq)]
pub struct DbVerticalDatum {
    /// Authority name.
    pub auth_name: String,
    /// Authority code.
    pub code: String,
    /// Vertical datum name.
    pub name: String,
    /// Ensemble accuracy if applicable.
    pub ensemble_accuracy: Option<f64>,
    /// Whether this record is deprecated.
    pub deprecated: bool,
}

/// Axis definition belonging to a [`DbCoordinateSystem`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DbAxis {
    /// Axis name.
    pub name: String,
    /// Axis abbreviation (e.g. `"Lat"`, `"Lon"`, `"E"`, `"N"`).
    pub abbrev: String,
    /// Axis orientation (`"north"`, `"east"`, `"up"`, `"down"`, `"west"`, `"south"`, etc.).
    pub orientation: String,
    /// 1-based axis order inside the coordinate system.
    pub order: u8,
    /// UOM authority name (`None` for ordinal / dimensionless axes).
    pub uom_auth_name: Option<String>,
    /// UOM code (`None` for ordinal / dimensionless axes).
    pub uom_code: Option<String>,
}

/// Coordinate system record and its ordered axes from `proj.db`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DbCoordinateSystem {
    /// Authority name.
    pub auth_name: String,
    /// Authority code.
    pub code: String,
    /// Coordinate system type (`"ellipsoidal"`, `"Cartesian"`, `"vertical"`, ...).
    pub cs_type: String,
    /// Number of dimensions.
    pub dimension: u8,
    /// Ordered axes.
    pub axes: Vec<DbAxis>,
}

/// Geodetic (`geographic 2D`, `geographic 3D`, or `geocentric`) CRS record from `proj.db`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DbGeodeticCrs {
    /// Authority name.
    pub auth_name: String,
    /// Authority code.
    pub code: String,
    /// CRS name.
    pub name: String,
    /// CRS type (`"geographic 2D"`, `"geographic 3D"`, `"geocentric"`).
    pub crs_type: String,
    /// Coordinate system authority.
    pub cs_auth_name: Option<String>,
    /// Coordinate system code.
    pub cs_code: Option<String>,
    /// Datum authority.
    pub datum_auth_name: Option<String>,
    /// Datum code.
    pub datum_code: Option<String>,
    /// Optional WKT/PROJ fallback definition if decomposed fields are absent.
    pub text_definition: Option<String>,
    /// Whether this CRS is deprecated.
    pub deprecated: bool,
}

/// Projected CRS record from `proj.db`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DbProjectedCrs {
    /// Authority name.
    pub auth_name: String,
    /// Authority code.
    pub code: String,
    /// CRS name.
    pub name: String,
    /// Coordinate system authority.
    pub cs_auth_name: Option<String>,
    /// Coordinate system code.
    pub cs_code: Option<String>,
    /// Base geodetic CRS authority.
    pub geodetic_crs_auth_name: String,
    /// Base geodetic CRS code.
    pub geodetic_crs_code: String,
    /// Conversion authority.
    pub conversion_auth_name: Option<String>,
    /// Conversion code.
    pub conversion_code: Option<String>,
    /// Optional WKT/PROJ fallback definition (e.g. `ESRI:102100`).
    pub text_definition: Option<String>,
    /// Whether this CRS is deprecated.
    pub deprecated: bool,
}

/// Vertical CRS record from `proj.db`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DbVerticalCrs {
    /// Authority name.
    pub auth_name: String,
    /// Authority code.
    pub code: String,
    /// Vertical CRS name.
    pub name: String,
    /// Coordinate system authority.
    pub cs_auth_name: String,
    /// Coordinate system code.
    pub cs_code: String,
    /// Vertical datum authority.
    pub datum_auth_name: String,
    /// Vertical datum code.
    pub datum_code: String,
    /// Whether this CRS is deprecated.
    pub deprecated: bool,
}

/// Compound CRS record from `proj.db`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DbCompoundCrs {
    /// Authority name.
    pub auth_name: String,
    /// Authority code.
    pub code: String,
    /// Compound CRS name.
    pub name: String,
    /// Horizontal CRS authority.
    pub horiz_crs_auth_name: String,
    /// Horizontal CRS code.
    pub horiz_crs_code: String,
    /// Vertical CRS authority.
    pub vertical_crs_auth_name: String,
    /// Vertical CRS code.
    pub vertical_crs_code: String,
    /// Whether this CRS is deprecated.
    pub deprecated: bool,
}

/// Individual conversion parameter entry from `conversion_table` + `conversion_param`.
#[derive(Debug, Clone, PartialEq)]
pub struct DbConversionParam {
    /// Parameter authority name.
    pub auth_name: String,
    /// Parameter EPSG/PROJ code (e.g. `"8801"`).
    pub code: String,
    /// Parameter name (e.g. `"Latitude of natural origin"`).
    pub name: String,
    /// Raw numeric value stored in `proj.db`.
    pub value: f64,
    /// Unit authority name.
    pub uom_auth_name: String,
    /// Unit code.
    pub uom_code: String,
}

/// Projection conversion record from `conversion_table` + `conversion_method` + `conversion_param`.
#[derive(Debug, Clone, PartialEq)]
pub struct DbConversion {
    /// Authority name.
    pub auth_name: String,
    /// Authority code.
    pub code: String,
    /// Conversion name.
    pub name: String,
    /// Method authority name.
    pub method_auth_name: String,
    /// Method code (e.g. `"9807"`, `"1024"`).
    pub method_code: String,
    /// Method name (e.g. `"Transverse Mercator"`).
    pub method_name: String,
    /// Ordered conversion parameters.
    pub params: Vec<DbConversionParam>,
    /// Whether this conversion is deprecated.
    pub deprecated: bool,
}

/// Helmert / Molodensky-Badekas transformation record from `helmert_transformation_table`.
#[derive(Debug, Clone, PartialEq)]
pub struct DbHelmertTransformation {
    /// Authority name.
    pub auth_name: String,
    /// Authority code.
    pub code: String,
    /// Operation name.
    pub name: String,
    /// Method authority name.
    pub method_auth_name: String,
    /// Method code (e.g. `"9603"`, `"9606"`, `"9607"`).
    pub method_code: String,
    /// Method name.
    pub method_name: String,
    /// Source CRS authority.
    pub source_crs_auth_name: String,
    /// Source CRS code.
    pub source_crs_code: String,
    /// Target CRS authority.
    pub target_crs_auth_name: String,
    /// Target CRS code.
    pub target_crs_code: String,
    /// Accuracy in meters (`None` if unknown).
    pub accuracy: Option<f64>,
    /// Translation X in `translation_uom` units.
    pub tx: f64,
    /// Translation Y in `translation_uom` units.
    pub ty: f64,
    /// Translation Z in `translation_uom` units.
    pub tz: f64,
    /// Translation UOM authority.
    pub translation_uom_auth_name: String,
    /// Translation UOM code.
    pub translation_uom_code: String,
    /// Rotation X in `rotation_uom` units.
    pub rx: Option<f64>,
    /// Rotation Y in `rotation_uom` units.
    pub ry: Option<f64>,
    /// Rotation Z in `rotation_uom` units.
    pub rz: Option<f64>,
    /// Rotation UOM authority.
    pub rotation_uom_auth_name: Option<String>,
    /// Rotation UOM code.
    pub rotation_uom_code: Option<String>,
    /// Scale difference in `scale_difference_uom` units.
    pub scale_difference: Option<f64>,
    /// Scale difference UOM authority.
    pub scale_difference_uom_auth_name: Option<String>,
    /// Scale difference UOM code.
    pub scale_difference_uom_code: Option<String>,
    /// Pivot X for Molodensky-Badekas.
    pub px: Option<f64>,
    /// Pivot Y for Molodensky-Badekas.
    pub py: Option<f64>,
    /// Pivot Z for Molodensky-Badekas.
    pub pz: Option<f64>,
    /// Pivot UOM authority.
    pub pivot_uom_auth_name: Option<String>,
    /// Pivot UOM code.
    pub pivot_uom_code: Option<String>,
    /// Whether this record is deprecated.
    pub deprecated: bool,
}

/// Grid transformation record from `grid_transformation`.
#[derive(Debug, Clone, PartialEq)]
pub struct DbGridTransformation {
    /// Authority name.
    pub auth_name: String,
    /// Authority code.
    pub code: String,
    /// Transformation name.
    pub name: String,
    /// Method name.
    pub method_name: String,
    /// Source CRS authority.
    pub source_crs_auth_name: String,
    /// Source CRS code.
    pub source_crs_code: String,
    /// Target CRS authority.
    pub target_crs_auth_name: String,
    /// Target CRS code.
    pub target_crs_code: String,
    /// Accuracy in meters.
    pub accuracy: Option<f64>,
    /// Referenced grid filename.
    pub grid_name: Option<String>,
    /// Whether this record is deprecated.
    pub deprecated: bool,
}

/// Geographic bounding box from `extent`.
#[derive(Debug, Clone, PartialEq)]
pub struct DbExtent {
    /// Authority name.
    pub auth_name: String,
    /// Authority code.
    pub code: String,
    /// Area name.
    pub name: String,
    /// Southern latitude in degrees.
    pub south_lat: f64,
    /// Northern latitude in degrees.
    pub north_lat: f64,
    /// Western longitude in degrees.
    pub west_lon: f64,
    /// Eastern longitude in degrees.
    pub east_lon: f64,
    /// Whether this extent is deprecated.
    pub deprecated: bool,
}

/// Alias name mapping entry from `alias_name`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DbAlias {
    /// Object table name (e.g. `"projected_crs"`).
    pub table_name: String,
    /// Object authority name.
    pub auth_name: String,
    /// Object code.
    pub code: String,
    /// Alternative name.
    pub alt_name: String,
    /// Alias source (e.g. `"EPSG"`, `"ESRI"`, `"PROJ"`).
    pub source: String,
}

/// Deprecation replacement mapping from `deprecation`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DbDeprecation {
    /// Object table name.
    pub table_name: String,
    /// Deprecated authority name.
    pub deprecated_auth_name: String,
    /// Deprecated code.
    pub deprecated_code: String,
    /// Replacement authority name.
    pub replacement_auth_name: String,
    /// Replacement code.
    pub replacement_code: String,
}

/// Supersession mapping from `supersession`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DbSupersession {
    /// Superseded object table name.
    pub superseded_table_name: String,
    /// Superseded authority name.
    pub superseded_auth_name: String,
    /// Superseded code.
    pub superseded_code: String,
    /// Replacement object table name.
    pub replacement_table_name: String,
    /// Replacement authority name.
    pub replacement_auth_name: String,
    /// Replacement code.
    pub replacement_code: String,
    /// Whether source and target CRS match.
    pub same_source_target_crs: bool,
}

const MAX_CACHE_KEY_BYTES: usize = 128;
const MAX_CACHE_ENTRIES: usize = 4096;

type AuthCodeCache<T> = HashMap<String, HashMap<String, T>>;
type ExtentsKey = (String, String, String);
type HelmertKey = (String, String, String, String);

#[derive(Default)]
struct ProjDbCache {
    layouts: HashMap<&'static str, Vec<Option<usize>>>,
    uoms: AuthCodeCache<UomInfo>,
    celestial_bodies: AuthCodeCache<String>,
    ellipsoids: AuthCodeCache<DbEllipsoid>,
    prime_meridians: AuthCodeCache<DbPrimeMeridian>,
    geodetic_datums: AuthCodeCache<DbGeodeticDatum>,
    vertical_datums: AuthCodeCache<DbVerticalDatum>,
    coordinate_systems: AuthCodeCache<DbCoordinateSystem>,
    geodetic_crs: AuthCodeCache<DbGeodeticCrs>,
    projected_crs: AuthCodeCache<DbProjectedCrs>,
    vertical_crs: AuthCodeCache<DbVerticalCrs>,
    compound_crs: AuthCodeCache<DbCompoundCrs>,
    method_names: AuthCodeCache<String>,
    param_names: AuthCodeCache<String>,
    conversions: AuthCodeCache<DbConversion>,
    helmerts: HashMap<HelmertKey, Vec<DbHelmertTransformation>>,
    extents_by_id: AuthCodeCache<DbExtent>,
    object_extents: HashMap<ExtentsKey, Vec<DbExtent>>,
    greenwich_hubs: AuthCodeCache<Vec<(String, String)>>,
}

/// Read-only `proj.db` query adapter backed by `sqlite3-readonly-rs`.
pub struct ProjDb {
    db: SqliteDb,
    path: Option<PathBuf>,
    axes_by_cs: HashMap<(String, String), Vec<DbAxis>>,
    cache: RefCell<ProjDbCache>,
}

impl fmt::Debug for ProjDb {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ProjDb")
            .field("path", &self.path)
            .field("cached_cs_axes", &self.axes_by_cs.len())
            .finish_non_exhaustive()
    }
}

fn cache_get<T: Clone>(cache: &AuthCodeCache<T>, auth: &str, code: &str) -> Option<T> {
    cache.get(auth).and_then(|m| m.get(code)).cloned()
}

fn cache_put<T>(cache: &mut AuthCodeCache<T>, auth: &str, code: &str, val: T) {
    if auth.len() > MAX_CACHE_KEY_BYTES || code.len() > MAX_CACHE_KEY_BYTES {
        return;
    }
    let total: usize = cache.values().map(HashMap::len).sum();
    if total >= MAX_CACHE_ENTRIES {
        cache.clear();
    }
    cache
        .entry(auth.to_owned())
        .or_default()
        .insert(code.to_owned(), val);
}

fn bounded_insert<K: Eq + core::hash::Hash, V>(map: &mut HashMap<K, V>, key: K, val: V) {
    if map.len() >= MAX_CACHE_ENTRIES {
        map.clear();
    }
    map.insert(key, val);
}

impl ProjDb {
    /// Open `proj.db` from a filesystem path and preload coordinate-system axes.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, ProjLiteError> {
        let path_buf = path.as_ref().to_path_buf();
        let db = SqliteDb::open(&path_buf)?;
        Self::from_sqlite(db, Some(path_buf))
    }

    /// Open `proj.db` from an in-memory byte slice and preload coordinate-system axes.
    pub fn open_bytes(bytes: &[u8]) -> Result<Self, ProjLiteError> {
        let db = SqliteDb::open_bytes(bytes)?;
        Self::from_sqlite(db, None)
    }

    fn from_sqlite(db: SqliteDb, path: Option<PathBuf>) -> Result<Self, ProjLiteError> {
        let axis_rows = db.scan("axis")?;
        let mut axes_by_cs: HashMap<(String, String), Vec<DbAxis>> = HashMap::new();
        let mut axis_layout = [None; AXIS_COLS.len()];
        for (i, row) in axis_rows.iter().enumerate() {
            if i == 0 {
                resolve_col_indices(row.columns(), &AXIS_COLS, &mut axis_layout);
            }
            let mut r = IndexedRow::new(row, &AXIS_COLS, &axis_layout);
            let cs_auth = r.req_str(0);
            let cs_code = r.req_code(1);
            let order = r.req_u8(2, "axis order");
            let axis = DbAxis {
                name: r.req_str(3),
                abbrev: r.req_str(4),
                orientation: r.req_str(5),
                order,
                uom_auth_name: r.opt_str(6),
                uom_code: r.opt_code(7),
            };
            r.finish()?;
            axes_by_cs.entry((cs_auth, cs_code)).or_default().push(axis);
        }
        for axes in axes_by_cs.values_mut() {
            axes.sort_by_key(|a| a.order);
        }
        Ok(Self {
            db,
            path,
            axes_by_cs,
            cache: RefCell::new(ProjDbCache::default()),
        })
    }

    /// Filesystem path of the opened database, if opened from disk.
    #[must_use]
    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    /// Return `true` if this database provides both `usage` and `extent` tables.
    #[must_use]
    pub fn has_extent_tables(&self) -> bool {
        self.db.columns("usage").is_ok() && self.db.columns("extent").is_ok()
    }

    fn row_reader<'a>(
        &self,
        table_key: &'static str,
        row: &'a Row,
        names: &'static [&'static str],
    ) -> IndexedRow<'a> {
        let layout_slice: Vec<Option<usize>> = {
            let mut cache = self.cache.borrow_mut();
            cache
                .layouts
                .entry(table_key)
                .or_insert_with(|| {
                    let mut slots = vec![None; names.len()];
                    resolve_col_indices(row.columns(), names, &mut slots);
                    slots
                })
                .clone()
        };
        IndexedRow::new_owned(row, names, layout_slice)
    }

    /// Read key/value metadata from the `metadata` table.
    pub fn metadata(&self) -> Result<DbMetadata, ProjLiteError> {
        let rows = self.db.scan("metadata")?;
        let mut meta = DbMetadata::default();
        let mut layout = [None; METADATA_COLS.len()];
        for (i, row) in rows.iter().enumerate() {
            if i == 0 {
                resolve_col_indices(row.columns(), &METADATA_COLS, &mut layout);
            }
            let mut r = IndexedRow::new(row, &METADATA_COLS, &layout);
            let k = r.req_str(0);
            let v = r.req_str(1);
            r.finish()?;
            match k.as_str() {
                "DATABASE.LAYOUT.VERSION.MAJOR" => meta.layout_major = Some(v.clone()),
                "DATABASE.LAYOUT.VERSION.MINOR" => meta.layout_minor = Some(v.clone()),
                "EPSG.VERSION" => meta.epsg_version = Some(v.clone()),
                "PROJ.VERSION" => meta.proj_version = Some(v.clone()),
                _ => {}
            }
            meta.entries.insert(k, v);
        }
        Ok(meta)
    }

    fn query_pk_one(
        &self,
        table: &str,
        auth_name: &str,
        code: &str,
    ) -> Result<Option<Row>, ProjLiteError> {
        let q = Query::new(table)
            .eq("auth_name", auth_name)
            .eq("code", code)
            .limit(1);
        let mut rows = self.db.query(&q)?;
        Ok(rows.pop())
    }

    /// Look up a `unit_of_measure` record by `(auth_name, code)`.
    pub fn get_uom(&self, auth_name: &str, code: &str) -> Result<Option<UomInfo>, ProjLiteError> {
        if let Some(hit) = cache_get(&self.cache.borrow().uoms, auth_name, code) {
            return Ok(Some(hit));
        }
        let Some(row) = self.query_pk_one("unit_of_measure", auth_name, code)? else {
            return Ok(None);
        };
        let mut r = self.row_reader("unit_of_measure", &row, &UOM_COLS);
        let unit_type_str = r.req_str(0);
        let auth_val = r.req_str(1);
        let code_val = r.req_code(2);
        let raw_cf = r.opt_f64(3);
        let name = r.req_str(4);
        let proj_short_name = r.opt_str(5);
        let deprecated = r.opt_bool(6);
        r.finish()?;
        let Some(category) = UnitCategory::from_db_str(&unit_type_str) else {
            return Err(ProjLiteError::DatabaseUnavailable(format!(
                "unknown UOM type '{unit_type_str}'"
            )));
        };
        let conv_factor = if crate::uom::is_sexagesimal_uom(&auth_val, &code_val) {
            None
        } else if auth_val == "EPSG"
            && matches!(code_val.as_str(), "9107" | "9108")
            && raw_cf.is_none()
        {
            Some(crate::DEG_TO_RAD)
        } else {
            raw_cf
        };
        if let Some(cf) = conv_factor
            && (!cf.is_finite() || cf <= 0.0)
        {
            return Err(ProjLiteError::DatabaseUnavailable(format!(
                "invalid UOM conv_factor {cf} for {auth_val}:{code_val}"
            )));
        }
        let out = UomInfo {
            auth_name: auth_val,
            code: code_val,
            name,
            category,
            conv_factor,
            proj_short_name,
            deprecated,
        };
        cache_put(
            &mut self.cache.borrow_mut().uoms,
            auth_name,
            code,
            out.clone(),
        );
        Ok(Some(out))
    }

    fn get_celestial_body_name(
        &self,
        auth_name: &str,
        code: &str,
    ) -> Result<String, ProjLiteError> {
        if let Some(hit) = cache_get(&self.cache.borrow().celestial_bodies, auth_name, code) {
            return Ok(hit);
        }
        let name = match self.query_pk_one("celestial_body", auth_name, code)? {
            Some(cbr) => {
                let mut cr = self.row_reader("celestial_body", &cbr, &NAME_COL);
                let cb_name = cr.opt_str(0);
                cr.finish()?;
                cb_name
            }
            None => None,
        };
        if let Some(cb_name) = name {
            cache_put(
                &mut self.cache.borrow_mut().celestial_bodies,
                auth_name,
                code,
                cb_name.clone(),
            );
            return Ok(cb_name);
        }
        Ok("Earth".to_owned())
    }

    /// Look up an `ellipsoid` record by `(auth_name, code)`.
    pub fn get_ellipsoid(
        &self,
        auth_name: &str,
        code: &str,
    ) -> Result<Option<DbEllipsoid>, ProjLiteError> {
        if let Some(hit) = cache_get(&self.cache.borrow().ellipsoids, auth_name, code) {
            return Ok(Some(hit));
        }
        let Some(row) = self.query_pk_one("ellipsoid", auth_name, code)? else {
            return Ok(None);
        };
        let mut r = self.row_reader("ellipsoid", &row, &ELLIPSOID_COLS);
        let cb_auth = r.req_str(0);
        let cb_code = r.req_code(1);
        let auth_out = r.req_str(2);
        let code_out = r.req_code(3);
        let name = r.req_str(4);
        let semi_major_axis = r.req_f64(5);
        let uom_auth_name = r.req_str(6);
        let uom_code = r.req_code(7);
        let inv_flattening = r.opt_f64(8);
        let semi_minor_axis = r.opt_f64(9);
        let deprecated = r.opt_bool(10);
        r.finish()?;
        let celestial_body = self.get_celestial_body_name(&cb_auth, &cb_code)?;
        let out = DbEllipsoid {
            auth_name: auth_out,
            code: code_out,
            name,
            celestial_body,
            semi_major_axis,
            uom_auth_name,
            uom_code,
            inv_flattening,
            semi_minor_axis,
            deprecated,
        };
        cache_put(
            &mut self.cache.borrow_mut().ellipsoids,
            auth_name,
            code,
            out.clone(),
        );
        Ok(Some(out))
    }

    /// Look up a `prime_meridian` record by `(auth_name, code)`.
    pub fn get_prime_meridian(
        &self,
        auth_name: &str,
        code: &str,
    ) -> Result<Option<DbPrimeMeridian>, ProjLiteError> {
        if let Some(hit) = cache_get(&self.cache.borrow().prime_meridians, auth_name, code) {
            return Ok(Some(hit));
        }
        let Some(row) = self.query_pk_one("prime_meridian", auth_name, code)? else {
            return Ok(None);
        };
        let mut r = self.row_reader("prime_meridian", &row, &PM_COLS);
        let out = DbPrimeMeridian {
            auth_name: r.req_str(0),
            code: r.req_code(1),
            name: r.req_str(2),
            longitude: r.req_f64(3),
            uom_auth_name: r.req_str(4),
            uom_code: r.req_code(5),
            deprecated: r.opt_bool(6),
        };
        r.finish()?;
        cache_put(
            &mut self.cache.borrow_mut().prime_meridians,
            auth_name,
            code,
            out.clone(),
        );
        Ok(Some(out))
    }

    /// Look up a `geodetic_datum` record by `(auth_name, code)`.
    pub fn get_geodetic_datum(
        &self,
        auth_name: &str,
        code: &str,
    ) -> Result<Option<DbGeodeticDatum>, ProjLiteError> {
        if let Some(hit) = cache_get(&self.cache.borrow().geodetic_datums, auth_name, code) {
            return Ok(Some(hit));
        }
        let Some(row) = self.query_pk_one("geodetic_datum", auth_name, code)? else {
            return Ok(None);
        };
        let mut r = self.row_reader("geodetic_datum", &row, &GEODETIC_DATUM_COLS);
        let out = DbGeodeticDatum {
            auth_name: r.req_str(0),
            code: r.req_code(1),
            name: r.req_str(2),
            ellipsoid_auth_name: r.req_str(3),
            ellipsoid_code: r.req_code(4),
            prime_meridian_auth_name: r.req_str(5),
            prime_meridian_code: r.req_code(6),
            ensemble_accuracy: r.opt_f64(7),
            deprecated: r.opt_bool(8),
        };
        r.finish()?;
        cache_put(
            &mut self.cache.borrow_mut().geodetic_datums,
            auth_name,
            code,
            out.clone(),
        );
        Ok(Some(out))
    }

    /// Look up a `vertical_datum` record by `(auth_name, code)`.
    pub fn get_vertical_datum(
        &self,
        auth_name: &str,
        code: &str,
    ) -> Result<Option<DbVerticalDatum>, ProjLiteError> {
        if let Some(hit) = cache_get(&self.cache.borrow().vertical_datums, auth_name, code) {
            return Ok(Some(hit));
        }
        let Some(row) = self.query_pk_one("vertical_datum", auth_name, code)? else {
            return Ok(None);
        };
        let mut r = self.row_reader("vertical_datum", &row, &VERTICAL_DATUM_COLS);
        let out = DbVerticalDatum {
            auth_name: r.req_str(0),
            code: r.req_code(1),
            name: r.req_str(2),
            ensemble_accuracy: r.opt_f64(3),
            deprecated: r.opt_bool(4),
        };
        r.finish()?;
        cache_put(
            &mut self.cache.borrow_mut().vertical_datums,
            auth_name,
            code,
            out.clone(),
        );
        Ok(Some(out))
    }

    /// Look up a `coordinate_system` record and its preloaded ordered axes.
    pub fn get_coordinate_system(
        &self,
        auth_name: &str,
        code: &str,
    ) -> Result<Option<DbCoordinateSystem>, ProjLiteError> {
        if let Some(hit) = cache_get(&self.cache.borrow().coordinate_systems, auth_name, code) {
            return Ok(Some(hit));
        }
        let Some(row) = self.query_pk_one("coordinate_system", auth_name, code)? else {
            return Ok(None);
        };
        let mut r = self.row_reader("coordinate_system", &row, &CS_COLS);
        let auth = r.req_str(0);
        let c = r.req_code(1);
        let dimension = r.req_u8(2, "cs dimension");
        let cs_type = r.req_str(3);
        r.finish()?;
        let axes = self
            .axes_by_cs
            .get(&(auth.clone(), c.clone()))
            .cloned()
            .unwrap_or_default();
        let res = DbCoordinateSystem {
            auth_name: auth,
            code: c,
            cs_type,
            dimension,
            axes,
        };
        cache_put(
            &mut self.cache.borrow_mut().coordinate_systems,
            auth_name,
            code,
            res.clone(),
        );
        Ok(Some(res))
    }

    /// Look up a `geodetic_crs` record by `(auth_name, code)`.
    pub fn get_geodetic_crs(
        &self,
        auth_name: &str,
        code: &str,
    ) -> Result<Option<DbGeodeticCrs>, ProjLiteError> {
        if let Some(hit) = cache_get(&self.cache.borrow().geodetic_crs, auth_name, code) {
            return Ok(Some(hit));
        }
        let Some(row) = self.query_pk_one("geodetic_crs", auth_name, code)? else {
            return Ok(None);
        };
        let mut r = self.row_reader("geodetic_crs", &row, &GEODETIC_CRS_COLS);
        let out = DbGeodeticCrs {
            auth_name: r.req_str(0),
            code: r.req_code(1),
            name: r.req_str(2),
            crs_type: r.req_str(3),
            cs_auth_name: r.opt_str(4),
            cs_code: r.opt_code(5),
            datum_auth_name: r.opt_str(6),
            datum_code: r.opt_code(7),
            text_definition: r.opt_str(8),
            deprecated: r.opt_bool(9),
        };
        r.finish()?;
        cache_put(
            &mut self.cache.borrow_mut().geodetic_crs,
            auth_name,
            code,
            out.clone(),
        );
        Ok(Some(out))
    }

    /// Look up a `projected_crs` record by `(auth_name, code)`.
    pub fn get_projected_crs(
        &self,
        auth_name: &str,
        code: &str,
    ) -> Result<Option<DbProjectedCrs>, ProjLiteError> {
        if let Some(hit) = cache_get(&self.cache.borrow().projected_crs, auth_name, code) {
            return Ok(Some(hit));
        }
        let Some(row) = self.query_pk_one("projected_crs", auth_name, code)? else {
            return Ok(None);
        };
        let mut r = self.row_reader("projected_crs", &row, &PROJECTED_CRS_COLS);
        let out = DbProjectedCrs {
            auth_name: r.req_str(0),
            code: r.req_code(1),
            name: r.req_str(2),
            cs_auth_name: r.opt_str(3),
            cs_code: r.opt_code(4),
            geodetic_crs_auth_name: r.req_str(5),
            geodetic_crs_code: r.req_code(6),
            conversion_auth_name: r.opt_str(7),
            conversion_code: r.opt_code(8),
            text_definition: r.opt_str(9),
            deprecated: r.opt_bool(10),
        };
        r.finish()?;
        cache_put(
            &mut self.cache.borrow_mut().projected_crs,
            auth_name,
            code,
            out.clone(),
        );
        Ok(Some(out))
    }

    /// Look up a `vertical_crs` record by `(auth_name, code)`.
    pub fn get_vertical_crs(
        &self,
        auth_name: &str,
        code: &str,
    ) -> Result<Option<DbVerticalCrs>, ProjLiteError> {
        if let Some(hit) = cache_get(&self.cache.borrow().vertical_crs, auth_name, code) {
            return Ok(Some(hit));
        }
        let Some(row) = self.query_pk_one("vertical_crs", auth_name, code)? else {
            return Ok(None);
        };
        let mut r = self.row_reader("vertical_crs", &row, &VERTICAL_CRS_COLS);
        let out = DbVerticalCrs {
            auth_name: r.req_str(0),
            code: r.req_code(1),
            name: r.req_str(2),
            cs_auth_name: r.req_str(3),
            cs_code: r.req_code(4),
            datum_auth_name: r.req_str(5),
            datum_code: r.req_code(6),
            deprecated: r.opt_bool(7),
        };
        r.finish()?;
        cache_put(
            &mut self.cache.borrow_mut().vertical_crs,
            auth_name,
            code,
            out.clone(),
        );
        Ok(Some(out))
    }

    /// Look up a `compound_crs` record by `(auth_name, code)`.
    pub fn get_compound_crs(
        &self,
        auth_name: &str,
        code: &str,
    ) -> Result<Option<DbCompoundCrs>, ProjLiteError> {
        if let Some(hit) = cache_get(&self.cache.borrow().compound_crs, auth_name, code) {
            return Ok(Some(hit));
        }
        let Some(row) = self.query_pk_one("compound_crs", auth_name, code)? else {
            return Ok(None);
        };
        let mut r = self.row_reader("compound_crs", &row, &COMPOUND_CRS_COLS);
        let out = DbCompoundCrs {
            auth_name: r.req_str(0),
            code: r.req_code(1),
            name: r.req_str(2),
            horiz_crs_auth_name: r.req_str(3),
            horiz_crs_code: r.req_code(4),
            vertical_crs_auth_name: r.req_str(5),
            vertical_crs_code: r.req_code(6),
            deprecated: r.opt_bool(7),
        };
        r.finish()?;
        cache_put(
            &mut self.cache.borrow_mut().compound_crs,
            auth_name,
            code,
            out.clone(),
        );
        Ok(Some(out))
    }

    /// Look up a conversion method name from `conversion_method` (falling back to `coordinate_operation_method`).
    pub fn get_method_name(
        &self,
        auth_name: &str,
        code: &str,
    ) -> Result<Option<String>, ProjLiteError> {
        if let Some(hit) = cache_get(&self.cache.borrow().method_names, auth_name, code) {
            return Ok(Some(hit));
        }
        for table in ["conversion_method", "coordinate_operation_method"] {
            if let Some(row) = self.query_pk_one(table, auth_name, code)? {
                let mut r = self.row_reader(table, &row, &NAME_COL);
                let name = r.req_str(0);
                r.finish()?;
                cache_put(
                    &mut self.cache.borrow_mut().method_names,
                    auth_name,
                    code,
                    name.clone(),
                );
                return Ok(Some(name));
            }
        }
        Ok(None)
    }

    /// Look up a conversion parameter name from `conversion_param`.
    pub fn get_conversion_param_name(
        &self,
        auth_name: &str,
        code: &str,
    ) -> Result<Option<String>, ProjLiteError> {
        if let Some(hit) = cache_get(&self.cache.borrow().param_names, auth_name, code) {
            return Ok(Some(hit));
        }
        let Some(row) = self.query_pk_one("conversion_param", auth_name, code)? else {
            return Ok(None);
        };
        let mut r = self.row_reader("conversion_param", &row, &NAME_COL);
        let name = r.req_str(0);
        r.finish()?;
        cache_put(
            &mut self.cache.borrow_mut().param_names,
            auth_name,
            code,
            name.clone(),
        );
        Ok(Some(name))
    }

    /// Look up a `conversion` record via `conversion_table` + `conversion_method` + `conversion_param`.
    pub fn get_conversion(
        &self,
        auth_name: &str,
        code: &str,
    ) -> Result<Option<DbConversion>, ProjLiteError> {
        if let Some(hit) = cache_get(&self.cache.borrow().conversions, auth_name, code) {
            return Ok(Some(hit));
        }
        let Some(row) = self.query_pk_one("conversion_table", auth_name, code)? else {
            return Ok(None);
        };
        let mut r = self.row_reader("conversion_table", &row, &CONVERSION_COLS);
        let conv_auth = r.req_str(0);
        let conv_code = r.req_code(1);
        let conv_name = r.req_str(2);
        let method_auth_name = r.opt_str(3).unwrap_or_else(|| "EPSG".to_owned());
        let method_code = r.opt_code(4).unwrap_or_default();
        let deprecated = r.opt_bool(5);

        let mut raw_params = Vec::new();
        for idx in 0..7 {
            let base = 6 + idx * 5;
            let Some(p_code) = r.opt_code(base + 1) else {
                continue;
            };
            let Some(p_auth) = r.opt_str(base) else {
                continue;
            };
            let Some(value) = r.opt_f64(base + 2) else {
                continue;
            };
            let uom_auth_name = r.req_str(base + 3);
            let uom_code = r.req_code(base + 4);
            raw_params.push((p_auth, p_code, value, uom_auth_name, uom_code));
        }
        r.finish()?;

        let method_name = if method_code.is_empty() {
            String::new()
        } else {
            match self.get_method_name(&method_auth_name, &method_code)? {
                Some(n) => n,
                None => method_code.clone(),
            }
        };
        let mut params = Vec::with_capacity(raw_params.len());
        for (p_auth, p_code, value, uom_auth_name, uom_code) in raw_params {
            let name = match self.get_conversion_param_name(&p_auth, &p_code)? {
                Some(n) => n,
                None => p_code.clone(),
            };
            params.push(DbConversionParam {
                auth_name: p_auth,
                code: p_code,
                name,
                value,
                uom_auth_name,
                uom_code,
            });
        }

        let res = DbConversion {
            auth_name: conv_auth,
            code: conv_code,
            name: conv_name,
            method_auth_name,
            method_code,
            method_name,
            params,
            deprecated,
        };
        cache_put(
            &mut self.cache.borrow_mut().conversions,
            auth_name,
            code,
            res.clone(),
        );
        Ok(Some(res))
    }

    /// Query `helmert_transformation_table` entries between `(src_auth, src_code)` and `(dst_auth, dst_code)`.
    pub fn query_helmert_transformations(
        &self,
        src_auth: &str,
        src_code: &str,
        dst_auth: &str,
        dst_code: &str,
    ) -> Result<Vec<DbHelmertTransformation>, ProjLiteError> {
        let key_opt = (src_auth.len() <= MAX_CACHE_KEY_BYTES
            && src_code.len() <= MAX_CACHE_KEY_BYTES
            && dst_auth.len() <= MAX_CACHE_KEY_BYTES
            && dst_code.len() <= MAX_CACHE_KEY_BYTES)
            .then(|| {
                (
                    src_auth.to_owned(),
                    src_code.to_owned(),
                    dst_auth.to_owned(),
                    dst_code.to_owned(),
                )
            });
        if let Some(ref key) = key_opt
            && let Some(hit) = self.cache.borrow().helmerts.get(key)
        {
            return Ok(hit.clone());
        }
        let q = Query::new("helmert_transformation_table")
            .eq("source_crs_auth_name", src_auth)
            .eq("source_crs_code", src_code)
            .eq("target_crs_auth_name", dst_auth)
            .eq("target_crs_code", dst_code);
        let rows = self.db.query(&q)?;
        let mut out = Vec::with_capacity(rows.len());
        let mut layout = [None; HELMERT_COLS.len()];
        for (i, row) in rows.iter().enumerate() {
            if i == 0 {
                resolve_col_indices(row.columns(), &HELMERT_COLS, &mut layout);
            }
            let mut r = IndexedRow::new(row, &HELMERT_COLS, &layout);
            let method_auth_name = r.req_str(0);
            let method_code = r.req_code(1);
            let auth_name = r.req_str(2);
            let code = r.req_code(3);
            let name = r.req_str(4);
            let source_crs_auth_name = r.req_str(5);
            let source_crs_code = r.req_code(6);
            let target_crs_auth_name = r.req_str(7);
            let target_crs_code = r.req_code(8);
            let accuracy = r.opt_f64(9);
            let tx = r.req_f64(10);
            let ty = r.req_f64(11);
            let tz = r.req_f64(12);
            let translation_uom_auth_name = r.req_str(13);
            let translation_uom_code = r.req_code(14);
            let rx = r.opt_f64(15);
            let ry = r.opt_f64(16);
            let rz = r.opt_f64(17);
            let rotation_uom_auth_name = r.opt_str(18);
            let rotation_uom_code = r.opt_code(19);
            let scale_difference = r.opt_f64(20);
            let scale_difference_uom_auth_name = r.opt_str(21);
            let scale_difference_uom_code = r.opt_code(22);
            let px = r.opt_f64(23);
            let py = r.opt_f64(24);
            let pz = r.opt_f64(25);
            let pivot_uom_auth_name = r.opt_str(26);
            let pivot_uom_code = r.opt_code(27);
            let deprecated = r.opt_bool(28);
            r.finish()?;
            let method_name = match self.get_method_name(&method_auth_name, &method_code)? {
                Some(n) => n,
                None => method_code.clone(),
            };
            out.push(DbHelmertTransformation {
                auth_name,
                code,
                name,
                method_auth_name,
                method_code,
                method_name,
                source_crs_auth_name,
                source_crs_code,
                target_crs_auth_name,
                target_crs_code,
                accuracy,
                tx,
                ty,
                tz,
                translation_uom_auth_name,
                translation_uom_code,
                rx,
                ry,
                rz,
                rotation_uom_auth_name,
                rotation_uom_code,
                scale_difference,
                scale_difference_uom_auth_name,
                scale_difference_uom_code,
                px,
                py,
                pz,
                pivot_uom_auth_name,
                pivot_uom_code,
                deprecated,
            });
        }
        if !out.is_empty()
            && let Some(key) = key_opt
        {
            bounded_insert(&mut self.cache.borrow_mut().helmerts, key, out.clone());
        }
        Ok(out)
    }

    /// Query Greenwich-based CRS hub candidates linked from a non-Greenwich CRS via
    /// EPSG `9601` (Longitude rotation) in `other_transformation`.
    pub fn find_greenwich_hubs(
        &self,
        src_auth: &str,
        src_code: &str,
    ) -> Result<Vec<(String, String)>, ProjLiteError> {
        if let Some(hit) = cache_get(&self.cache.borrow().greenwich_hubs, src_auth, src_code) {
            return Ok(hit);
        }
        if self.db.columns("other_transformation").is_err() {
            return Ok(Vec::new());
        }
        let q = Query::new("other_transformation")
            .eq("source_crs_auth_name", src_auth)
            .eq("source_crs_code", src_code)
            .eq("method_code", "9601");
        let rows = self.db.query(&q)?;
        let mut ranked: Vec<(bool, f64, String, String)> = Vec::with_capacity(rows.len());
        let mut layout = [None; OTHER_HUB_COLS.len()];
        for (i, row) in rows.iter().enumerate() {
            if i == 0 {
                resolve_col_indices(row.columns(), &OTHER_HUB_COLS, &mut layout);
            }
            let mut r = IndexedRow::new(row, &OTHER_HUB_COLS, &layout);
            let dst_auth = r.opt_str(0);
            let dst_code = r.opt_code(1);
            let accuracy = r.opt_f64(2).unwrap_or(9999.0);
            let deprecated = r.opt_bool(3);
            r.finish()?;
            if let (Some(a), Some(c)) = (dst_auth, dst_code) {
                ranked.push((deprecated, accuracy, a, c));
            }
        }
        ranked.sort_by(|x, y| {
            x.0.cmp(&y.0)
                .then_with(|| x.1.total_cmp(&y.1))
                .then_with(|| x.2.cmp(&y.2))
                .then_with(|| x.3.cmp(&y.3))
        });
        let mut out: Vec<(String, String)> = Vec::new();
        for (_, _, a, c) in ranked {
            if !out.iter().any(|(ea, ec)| ea == &a && ec == &c) {
                out.push((a, c));
            }
        }
        if !out.is_empty() {
            cache_put(
                &mut self.cache.borrow_mut().greenwich_hubs,
                src_auth,
                src_code,
                out.clone(),
            );
        }
        Ok(out)
    }

    /// Query `grid_transformation` entries between `(src_auth, src_code)` and `(dst_auth, dst_code)`.
    pub fn query_grid_transformations(
        &self,
        src_auth: &str,
        src_code: &str,
        dst_auth: &str,
        dst_code: &str,
    ) -> Result<Vec<DbGridTransformation>, ProjLiteError> {
        let q = Query::new("grid_transformation")
            .eq("source_crs_auth_name", src_auth)
            .eq("source_crs_code", src_code)
            .eq("target_crs_auth_name", dst_auth)
            .eq("target_crs_code", dst_code);
        let rows = self.db.query(&q)?;
        let mut out = Vec::with_capacity(rows.len());
        let mut layout = [None; GRID_COLS.len()];
        for (i, row) in rows.iter().enumerate() {
            if i == 0 {
                resolve_col_indices(row.columns(), &GRID_COLS, &mut layout);
            }
            let mut r = IndexedRow::new(row, &GRID_COLS, &layout);
            let entry = DbGridTransformation {
                auth_name: r.req_str(0),
                code: r.req_code(1),
                name: r.req_str(2),
                method_name: r.req_str(3),
                source_crs_auth_name: r.req_str(4),
                source_crs_code: r.req_code(5),
                target_crs_auth_name: r.req_str(6),
                target_crs_code: r.req_code(7),
                accuracy: r.opt_f64(8),
                grid_name: r.opt_str(9),
                deprecated: r.opt_bool(10),
            };
            r.finish()?;
            out.push(entry);
        }
        Ok(out)
    }

    /// Query `alias_name` records by target object code (uses `idx_alias_name_code`).
    pub fn get_aliases_for_code(&self, code: &str) -> Result<Vec<DbAlias>, ProjLiteError> {
        let q = Query::new("alias_name").eq("code", code);
        let rows = self.db.query(&q)?;
        decode_aliases(&rows)
    }

    /// Search `alias_name` case-insensitively by `alt_name`, optionally filtered by `table_name`.
    pub fn find_by_alias_name(
        &self,
        table_name: Option<&str>,
        alt_name: &str,
    ) -> Result<Vec<DbAlias>, ProjLiteError> {
        let rows = self.db.scan("alias_name")?;
        let mut out = Vec::new();
        let mut layout = [None; ALIAS_COLS.len()];
        for (i, row) in rows.iter().enumerate() {
            if i == 0 {
                resolve_col_indices(row.columns(), &ALIAS_COLS, &mut layout);
            }
            let alias = row_to_alias(row, &layout)?;
            if let Some(tbl) = table_name
                && alias.table_name != tbl
            {
                continue;
            }
            if alias.alt_name.eq_ignore_ascii_case(alt_name) {
                out.push(alias);
            }
        }
        Ok(out)
    }

    /// Look up a replacement record in `deprecation` using `deprecation_idx`.
    pub fn get_deprecation(
        &self,
        table_name: &str,
        auth_name: &str,
        code: &str,
    ) -> Result<Option<DbDeprecation>, ProjLiteError> {
        let q = Query::new("deprecation")
            .eq("table_name", table_name)
            .eq("deprecated_auth_name", auth_name)
            .eq("deprecated_code", code)
            .limit(1);
        let Some(row) = self.db.query(&q)?.into_iter().next() else {
            return Ok(None);
        };
        let mut r = self.row_reader("deprecation", &row, &DEPRECATION_COLS);
        let out = DbDeprecation {
            table_name: r.req_str(0),
            deprecated_auth_name: r.req_str(1),
            deprecated_code: r.req_code(2),
            replacement_auth_name: r.req_str(3),
            replacement_code: r.req_code(4),
        };
        r.finish()?;
        Ok(Some(out))
    }

    /// Query `supersession` entries using `supersession_idx`.
    pub fn get_supersessions(
        &self,
        table_name: &str,
        auth_name: &str,
        code: &str,
    ) -> Result<Vec<DbSupersession>, ProjLiteError> {
        let q = Query::new("supersession")
            .eq("superseded_table_name", table_name)
            .eq("superseded_auth_name", auth_name)
            .eq("superseded_code", code);
        let rows = self.db.query(&q)?;
        let mut out = Vec::with_capacity(rows.len());
        let mut layout = [None; SUPERSESSION_COLS.len()];
        for (i, row) in rows.iter().enumerate() {
            if i == 0 {
                resolve_col_indices(row.columns(), &SUPERSESSION_COLS, &mut layout);
            }
            let mut r = IndexedRow::new(row, &SUPERSESSION_COLS, &layout);
            let item = DbSupersession {
                superseded_table_name: r.req_str(0),
                superseded_auth_name: r.req_str(1),
                superseded_code: r.req_code(2),
                replacement_table_name: r.req_str(3),
                replacement_auth_name: r.req_str(4),
                replacement_code: r.req_code(5),
                same_source_target_crs: r.opt_bool(6),
            };
            r.finish()?;
            out.push(item);
        }
        Ok(out)
    }

    fn get_extent_by_id(
        &self,
        ext_auth: &str,
        ext_code: &str,
    ) -> Result<Option<DbExtent>, ProjLiteError> {
        if let Some(hit) = cache_get(&self.cache.borrow().extents_by_id, ext_auth, ext_code) {
            return Ok(Some(hit));
        }
        let Some(ext) = self.query_pk_one("extent", ext_auth, ext_code)? else {
            return Ok(None);
        };
        let mut r = self.row_reader("extent", &ext, &EXTENT_COLS);
        let south_opt = r.opt_f64(0);
        let north_opt = r.opt_f64(1);
        let west_opt = r.opt_f64(2);
        let east_opt = r.opt_f64(3);
        let auth_out = r.req_str(4);
        let code_out = r.req_code(5);
        let name = r.req_str(6);
        let deprecated = r.opt_bool(7);
        r.finish()?;
        let res = match (south_opt, north_opt, west_opt, east_opt) {
            (Some(south_lat), Some(north_lat), Some(west_lon), Some(east_lon)) => Some(DbExtent {
                auth_name: auth_out,
                code: code_out,
                name,
                south_lat,
                north_lat,
                west_lon,
                east_lon,
                deprecated,
            }),
            _ => None,
        };
        if let Some(ref ext) = res {
            cache_put(
                &mut self.cache.borrow_mut().extents_by_id,
                ext_auth,
                ext_code,
                ext.clone(),
            );
        }
        Ok(res)
    }

    /// Look up all valid geographic extents linked to an object via `usage` -> `extent`.
    pub fn get_object_extents(
        &self,
        table_name: &str,
        auth_name: &str,
        code: &str,
    ) -> Result<Vec<DbExtent>, ProjLiteError> {
        let key_opt = (table_name.len() <= MAX_CACHE_KEY_BYTES
            && auth_name.len() <= MAX_CACHE_KEY_BYTES
            && code.len() <= MAX_CACHE_KEY_BYTES)
            .then(|| (table_name.to_owned(), auth_name.to_owned(), code.to_owned()));
        if let Some(ref key) = key_opt
            && let Some(hit) = self.cache.borrow().object_extents.get(key)
        {
            return Ok(hit.clone());
        }
        let q = Query::new("usage")
            .eq("object_table_name", table_name)
            .eq("object_auth_name", auth_name)
            .eq("object_code", code);
        let usage_rows = self.db.query(&q)?;
        let mut out = Vec::with_capacity(usage_rows.len());
        let mut layout = [None; USAGE_COLS.len()];
        for (i, usage_row) in usage_rows.iter().enumerate() {
            if i == 0 {
                resolve_col_indices(usage_row.columns(), &USAGE_COLS, &mut layout);
            }
            let mut ur = IndexedRow::new(usage_row, &USAGE_COLS, &layout);
            let ext_auth = ur.req_str(0);
            let ext_code = ur.req_code(1);
            ur.finish()?;
            if let Some(ext) = self.get_extent_by_id(&ext_auth, &ext_code)? {
                out.push(ext);
            }
        }
        if !out.is_empty()
            && let Some(key) = key_opt
        {
            bounded_insert(
                &mut self.cache.borrow_mut().object_extents,
                key,
                out.clone(),
            );
        }
        Ok(out)
    }

    /// Look up the first geographic extent linked to an object via `usage` -> `extent`.
    pub fn get_object_extent(
        &self,
        table_name: &str,
        auth_name: &str,
        code: &str,
    ) -> Result<Option<DbExtent>, ProjLiteError> {
        Ok(self
            .get_object_extents(table_name, auth_name, code)?
            .into_iter()
            .next())
    }

    /// List all distinct authority names present across CRS tables in `proj.db`.
    pub fn list_authorities(&self) -> Result<Vec<String>, ProjLiteError> {
        let mut set = BTreeSet::new();
        for table in [
            "geodetic_crs",
            "projected_crs",
            "vertical_crs",
            "compound_crs",
        ] {
            let rows = self.db.scan(table)?;
            let mut layout = [None; AUTH_COL.len()];
            for (i, row) in rows.iter().enumerate() {
                if i == 0 {
                    resolve_col_indices(row.columns(), &AUTH_COL, &mut layout);
                }
                let mut r = IndexedRow::new(row, &AUTH_COL, &layout);
                let auth = r.req_str(0);
                r.finish()?;
                set.insert(auth);
            }
        }
        Ok(set.into_iter().collect())
    }

    /// List codes for `auth_name` inside `table` (`geodetic_crs`, `projected_crs`, etc.).
    pub fn list_codes(
        &self,
        auth_name: &str,
        table: &str,
        allow_deprecated: bool,
    ) -> Result<Vec<String>, ProjLiteError> {
        let q = Query::new(table).eq("auth_name", auth_name);
        let rows = self.db.query(&q)?;
        let mut out = Vec::with_capacity(rows.len());
        let mut layout = [None; LIST_CODE_COLS.len()];
        for (i, row) in rows.iter().enumerate() {
            if i == 0 {
                resolve_col_indices(row.columns(), &LIST_CODE_COLS, &mut layout);
            }
            let mut r = IndexedRow::new(row, &LIST_CODE_COLS, &layout);
            let deprecated = r.opt_bool(0);
            let code = r.req_code(1);
            r.finish()?;
            if !allow_deprecated && deprecated {
                continue;
            }
            out.push(code);
        }
        Ok(out)
    }
}

fn decode_aliases(rows: &[Row]) -> Result<Vec<DbAlias>, ProjLiteError> {
    let mut out = Vec::with_capacity(rows.len());
    let mut layout = [None; ALIAS_COLS.len()];
    for (i, row) in rows.iter().enumerate() {
        if i == 0 {
            resolve_col_indices(row.columns(), &ALIAS_COLS, &mut layout);
        }
        out.push(row_to_alias(row, &layout)?);
    }
    Ok(out)
}

fn row_to_alias(row: &Row, layout: &[Option<usize>]) -> Result<DbAlias, ProjLiteError> {
    let mut r = IndexedRow::new(row, &ALIAS_COLS, layout);
    let out = DbAlias {
        table_name: r.req_str(0),
        auth_name: r.req_str(1),
        code: r.req_code(2),
        alt_name: r.req_str(3),
        source: r.req_str(4),
    };
    r.finish()?;
    Ok(out)
}

fn resolve_col_indices(columns: &[String], expected: &[&str], out: &mut [Option<usize>]) {
    for (idx, col) in columns.iter().enumerate() {
        for (slot, name) in out.iter_mut().zip(expected.iter()) {
            if slot.is_none() && col.eq_ignore_ascii_case(name) {
                *slot = Some(idx);
                break;
            }
        }
    }
}

const AXIS_COLS: [&str; 8] = [
    "coordinate_system_auth_name",
    "coordinate_system_code",
    "coordinate_system_order",
    "name",
    "abbrev",
    "orientation",
    "uom_auth_name",
    "uom_code",
];
const METADATA_COLS: [&str; 2] = ["key", "value"];
const UOM_COLS: [&str; 7] = [
    "type",
    "auth_name",
    "code",
    "conv_factor",
    "name",
    "proj_short_name",
    "deprecated",
];
const NAME_COL: [&str; 1] = ["name"];
const ELLIPSOID_COLS: [&str; 11] = [
    "celestial_body_auth_name",
    "celestial_body_code",
    "auth_name",
    "code",
    "name",
    "semi_major_axis",
    "uom_auth_name",
    "uom_code",
    "inv_flattening",
    "semi_minor_axis",
    "deprecated",
];
const PM_COLS: [&str; 7] = [
    "auth_name",
    "code",
    "name",
    "longitude",
    "uom_auth_name",
    "uom_code",
    "deprecated",
];
const GEODETIC_DATUM_COLS: [&str; 9] = [
    "auth_name",
    "code",
    "name",
    "ellipsoid_auth_name",
    "ellipsoid_code",
    "prime_meridian_auth_name",
    "prime_meridian_code",
    "ensemble_accuracy",
    "deprecated",
];
const VERTICAL_DATUM_COLS: [&str; 5] = [
    "auth_name",
    "code",
    "name",
    "ensemble_accuracy",
    "deprecated",
];
const CS_COLS: [&str; 4] = ["auth_name", "code", "dimension", "type"];
const GEODETIC_CRS_COLS: [&str; 10] = [
    "auth_name",
    "code",
    "name",
    "type",
    "coordinate_system_auth_name",
    "coordinate_system_code",
    "datum_auth_name",
    "datum_code",
    "text_definition",
    "deprecated",
];
const PROJECTED_CRS_COLS: [&str; 11] = [
    "auth_name",
    "code",
    "name",
    "coordinate_system_auth_name",
    "coordinate_system_code",
    "geodetic_crs_auth_name",
    "geodetic_crs_code",
    "conversion_auth_name",
    "conversion_code",
    "text_definition",
    "deprecated",
];
const VERTICAL_CRS_COLS: [&str; 8] = [
    "auth_name",
    "code",
    "name",
    "coordinate_system_auth_name",
    "coordinate_system_code",
    "datum_auth_name",
    "datum_code",
    "deprecated",
];
const COMPOUND_CRS_COLS: [&str; 8] = [
    "auth_name",
    "code",
    "name",
    "horiz_crs_auth_name",
    "horiz_crs_code",
    "vertical_crs_auth_name",
    "vertical_crs_code",
    "deprecated",
];
const CONVERSION_COLS: [&str; 41] = [
    "auth_name",
    "code",
    "name",
    "method_auth_name",
    "method_code",
    "deprecated",
    "param1_auth_name",
    "param1_code",
    "param1_value",
    "param1_uom_auth_name",
    "param1_uom_code",
    "param2_auth_name",
    "param2_code",
    "param2_value",
    "param2_uom_auth_name",
    "param2_uom_code",
    "param3_auth_name",
    "param3_code",
    "param3_value",
    "param3_uom_auth_name",
    "param3_uom_code",
    "param4_auth_name",
    "param4_code",
    "param4_value",
    "param4_uom_auth_name",
    "param4_uom_code",
    "param5_auth_name",
    "param5_code",
    "param5_value",
    "param5_uom_auth_name",
    "param5_uom_code",
    "param6_auth_name",
    "param6_code",
    "param6_value",
    "param6_uom_auth_name",
    "param6_uom_code",
    "param7_auth_name",
    "param7_code",
    "param7_value",
    "param7_uom_auth_name",
    "param7_uom_code",
];
const HELMERT_COLS: [&str; 29] = [
    "method_auth_name",
    "method_code",
    "auth_name",
    "code",
    "name",
    "source_crs_auth_name",
    "source_crs_code",
    "target_crs_auth_name",
    "target_crs_code",
    "accuracy",
    "tx",
    "ty",
    "tz",
    "translation_uom_auth_name",
    "translation_uom_code",
    "rx",
    "ry",
    "rz",
    "rotation_uom_auth_name",
    "rotation_uom_code",
    "scale_difference",
    "scale_difference_uom_auth_name",
    "scale_difference_uom_code",
    "px",
    "py",
    "pz",
    "pivot_uom_auth_name",
    "pivot_uom_code",
    "deprecated",
];
const OTHER_HUB_COLS: [&str; 4] = [
    "target_crs_auth_name",
    "target_crs_code",
    "accuracy",
    "deprecated",
];
const GRID_COLS: [&str; 11] = [
    "auth_name",
    "code",
    "name",
    "method_name",
    "source_crs_auth_name",
    "source_crs_code",
    "target_crs_auth_name",
    "target_crs_code",
    "accuracy",
    "grid_name",
    "deprecated",
];
const ALIAS_COLS: [&str; 5] = ["table_name", "auth_name", "code", "alt_name", "source"];
const DEPRECATION_COLS: [&str; 5] = [
    "table_name",
    "deprecated_auth_name",
    "deprecated_code",
    "replacement_auth_name",
    "replacement_code",
];
const SUPERSESSION_COLS: [&str; 7] = [
    "superseded_table_name",
    "superseded_auth_name",
    "superseded_code",
    "replacement_table_name",
    "replacement_auth_name",
    "replacement_code",
    "same_source_target_crs",
];
const USAGE_COLS: [&str; 2] = ["extent_auth_name", "extent_code"];
const EXTENT_COLS: [&str; 8] = [
    "south_lat",
    "north_lat",
    "west_lon",
    "east_lon",
    "auth_name",
    "code",
    "name",
    "deprecated",
];
const AUTH_COL: [&str; 1] = ["auth_name"];
const LIST_CODE_COLS: [&str; 2] = ["deprecated", "code"];

fn val_to_code(val: &Value) -> Option<String> {
    match val {
        Value::Integer(i) => Some(i.to_string()),
        Value::Text(s) => Some(s.clone()),
        _ => None,
    }
}

enum LayoutRef<'a> {
    Borrowed(&'a [Option<usize>]),
    Owned(Vec<Option<usize>>),
}

impl LayoutRef<'_> {
    fn get(&self, slot: usize) -> Option<usize> {
        match self {
            Self::Borrowed(s) => s[slot],
            Self::Owned(v) => v[slot],
        }
    }
}

struct IndexedRow<'a> {
    row: &'a Row,
    names: &'static [&'static str],
    layout: LayoutRef<'a>,
    err: Option<ProjLiteError>,
}

impl<'a> IndexedRow<'a> {
    const fn new(
        row: &'a Row,
        names: &'static [&'static str],
        layout: &'a [Option<usize>],
    ) -> Self {
        Self {
            row,
            names,
            layout: LayoutRef::Borrowed(layout),
            err: None,
        }
    }

    const fn new_owned(
        row: &'a Row,
        names: &'static [&'static str],
        layout: Vec<Option<usize>>,
    ) -> Self {
        Self {
            row,
            names,
            layout: LayoutRef::Owned(layout),
            err: None,
        }
    }

    fn fail(&mut self, err: ProjLiteError) {
        if self.err.is_none() {
            self.err = Some(err);
        }
    }

    fn get_val(&mut self, slot: usize) -> Option<&'a Value> {
        let Some(col_idx) = self.layout.get(slot) else {
            self.fail(ProjLiteError::DatabaseUnavailable(format!(
                "missing column '{}'",
                self.names[slot]
            )));
            return None;
        };
        self.row.get(col_idx)
    }

    fn req_str(&mut self, slot: usize) -> String {
        let Some(s) = self.opt_str(slot) else {
            self.fail(ProjLiteError::DatabaseUnavailable(format!(
                "missing text column '{}'",
                self.names[slot]
            )));
            return String::new();
        };
        s
    }

    fn opt_str(&mut self, slot: usize) -> Option<String> {
        let val = self.get_val(slot)?;
        match val {
            Value::Null => None,
            Value::Text(s) => Some(s.clone()),
            other => {
                self.fail(ProjLiteError::DatabaseUnavailable(format!(
                    "column '{}' expected TEXT or NULL, got {other:?}",
                    self.names[slot]
                )));
                None
            }
        }
    }

    fn req_code(&mut self, slot: usize) -> String {
        let Some(c) = self.opt_code(slot) else {
            self.fail(ProjLiteError::DatabaseUnavailable(format!(
                "missing code column '{}'",
                self.names[slot]
            )));
            return String::new();
        };
        c
    }

    fn opt_code(&mut self, slot: usize) -> Option<String> {
        let val = self.get_val(slot)?;
        val_to_code(val)
    }

    fn req_f64(&mut self, slot: usize) -> f64 {
        let Some(v) = self.opt_f64(slot) else {
            self.fail(ProjLiteError::DatabaseUnavailable(format!(
                "missing float column '{}'",
                self.names[slot]
            )));
            return 0.0;
        };
        v
    }

    fn opt_f64(&mut self, slot: usize) -> Option<f64> {
        let val = self.get_val(slot)?;
        match val {
            Value::Null => None,
            other => {
                if let Some(v) = other.as_f64() {
                    Some(v)
                } else {
                    self.fail(ProjLiteError::DatabaseUnavailable(format!(
                        "column '{}' expected REAL/INTEGER or NULL, got {other:?}",
                        self.names[slot]
                    )));
                    None
                }
            }
        }
    }

    fn req_u8(&mut self, slot: usize, label: &str) -> u8 {
        let Some(val) = self.get_val(slot) else {
            return 0;
        };
        match val {
            Value::Integer(v) => {
                if let Ok(n) = u8::try_from(*v) {
                    n
                } else {
                    self.fail(ProjLiteError::DatabaseUnavailable(format!(
                        "invalid {label} {v}"
                    )));
                    0
                }
            }
            Value::Null => {
                self.fail(ProjLiteError::DatabaseUnavailable(format!(
                    "missing {label} column '{}'",
                    self.names[slot]
                )));
                0
            }
            other => {
                self.fail(ProjLiteError::DatabaseUnavailable(format!(
                    "column '{}' expected INTEGER, got {other:?}",
                    self.names[slot]
                )));
                0
            }
        }
    }

    fn opt_bool(&mut self, slot: usize) -> bool {
        let Some(val) = self.get_val(slot) else {
            return false;
        };
        match val {
            Value::Null => false,
            Value::Integer(v) => *v != 0,
            other => {
                self.fail(ProjLiteError::DatabaseUnavailable(format!(
                    "column '{}' expected INTEGER or NULL, got {other:?}",
                    self.names[slot]
                )));
                false
            }
        }
    }

    fn finish(self) -> Result<(), ProjLiteError> {
        match self.err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        AuthCodeCache, MAX_CACHE_ENTRIES, MAX_CACHE_KEY_BYTES, ProjDb, bounded_insert, cache_get,
        cache_put,
    };
    use std::collections::HashMap;
    use std::path::Path;

    #[test]
    fn bounded_cache_skips_oversized_and_clears_at_capacity() {
        let mut ac: AuthCodeCache<usize> = HashMap::new();
        let long_code = "X".repeat(MAX_CACHE_KEY_BYTES + 1);
        cache_put(&mut ac, "EPSG", &long_code, 1);
        assert!(cache_get(&ac, "EPSG", &long_code).is_none());
        assert!(ac.is_empty());

        for i in 0..MAX_CACHE_ENTRIES {
            cache_put(&mut ac, "EPSG", &i.to_string(), i);
        }
        assert_eq!(ac.get("EPSG").map_or(0, HashMap::len), MAX_CACHE_ENTRIES);
        cache_put(&mut ac, "EPSG", "overflow", 99);
        assert_eq!(ac.get("EPSG").map_or(0, HashMap::len), 1);
        assert_eq!(cache_get(&ac, "EPSG", "overflow"), Some(99));

        let mut flat: HashMap<usize, usize> = HashMap::new();
        for i in 0..MAX_CACHE_ENTRIES {
            bounded_insert(&mut flat, i, i);
        }
        assert_eq!(flat.len(), MAX_CACHE_ENTRIES);
        bounded_insert(&mut flat, MAX_CACHE_ENTRIES, 42);
        assert_eq!(flat.len(), 1);
        assert_eq!(flat.get(&MAX_CACHE_ENTRIES), Some(&42));

        let db_path = Path::new("/usr/share/proj/proj.db");
        if db_path.exists() {
            let db = ProjDb::open(db_path).unwrap();
            assert!(
                db.query_helmert_transformations("EPSG", &long_code, "EPSG", "4326")
                    .unwrap()
                    .is_empty()
            );
            assert!(
                db.query_helmert_transformations("EPSG", "99999999", "EPSG", "4326")
                    .unwrap()
                    .is_empty()
            );
            assert!(
                db.get_object_extents("geodetic_crs", "EPSG", &long_code)
                    .unwrap()
                    .is_empty()
            );
            assert!(
                db.get_object_extents("geodetic_crs", "EPSG", "99999999")
                    .unwrap()
                    .is_empty()
            );
            assert!(db.get_ellipsoid("EPSG", "99999999").unwrap().is_none());
            assert!(db.cache.borrow().helmerts.is_empty());
            assert!(db.cache.borrow().object_extents.is_empty());
            assert!(db.cache.borrow().ellipsoids.is_empty());
        }
    }
}
