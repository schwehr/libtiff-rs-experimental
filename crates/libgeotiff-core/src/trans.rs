// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Raster <-> PCS coordinate transformations (`GTIFImageToPCS` & `GTIFPCSToImage`) (`S2-T08`).
//!
//! Precedence follows the `GeoTIFF` 1.0 / OGC 1.1 specification:
//! 1. `ModelTransformationTag (34264)` (4x4 affine / homogeneous transform + inversion)
//! 2. `ModelTiepointTag (33922)` + `ModelPixelScaleTag (33550)`
//! 3. Multi-tiepoint (`>= 3` GCPs in `ModelTiepointTag 33922`) 2D affine least-squares solver

use crate::geokeys::GeoTiff;
use crate::host::{GeoTiffError, GeoTiffHost, TagData};
use crate::xtiff::tags;

/// `GTRasterTypeGeoKey` (`1025`) tag value.
pub const GT_RASTER_TYPE_GEOKEY: u16 = 1025;

const SINGULAR_EPS: f64 = 1e-12;

/// `GeoTIFF` raster pixel interpretation (`GTRasterTypeGeoKey = 1025`).
#[repr(u16)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RasterType {
    /// Standard pixel-fills-grid-cell (`RasterPixelIsArea = 1`).
    #[default]
    PixelIsArea = 1,
    /// Pixel value at grid vertex (`RasterPixelIsPoint = 2`).
    PixelIsPoint = 2,
}

impl RasterType {
    /// Returns the half-pixel offset from pixel corner `(col, row)` to pixel center (`0.5` for
    /// `PixelIsArea`, `0.0` for `PixelIsPoint`).
    #[must_use]
    pub const fn center_offset(self) -> f64 {
        match self {
            Self::PixelIsArea => 0.5,
            Self::PixelIsPoint => 0.0,
        }
    }
}

/// Active georeferencing method resolved from TIFF tags per `GeoTIFF` spec precedence.
#[derive(Debug, Clone, PartialEq)]
pub enum TransformMethod {
    /// 4x4 row-major matrix from `ModelTransformationTag (34264)`.
    ModelTransformation([f64; 16]),
    /// Single tiepoint (`33922`) combined with `ModelPixelScaleTag (33550)`.
    PixelScaleAndTiepoint {
        /// `[scale_x, scale_y, scale_z]`.
        scale: [f64; 3],
        /// `[i, j, k, x, y, z]`.
        tiepoint: [f64; 6],
    },
    /// 2D affine least-squares fit (`X = a0 + a1*i + a2*j`, `Y = b0 + b1*i + b2*j`)
    /// solved from `>= 3` tiepoints in `ModelTiepointTag (33922)`.
    MultiTiepointAffine {
        /// Centered affine parameters `[mean_i, mean_j, mean_x, mean_y]`.
        origin: [f64; 4],
        /// Linear coefficients `[a1, a2, b1, b2]`.
        coeffs: [f64; 4],
        /// Root-mean-square residual across input tiepoints.
        residual_rms: f64,
    },
}

/// Reads `GTRasterTypeGeoKey (1025)` from `gtif`, defaulting to [`RasterType::PixelIsArea`].
#[must_use]
pub fn raster_type(gtif: &mut GeoTiff<'_>) -> RasterType {
    if gtif.key_get_short_first(GT_RASTER_TYPE_GEOKEY) == Some(2) {
        RasterType::PixelIsPoint
    } else {
        RasterType::PixelIsArea
    }
}

/// Resolves the highest-precedence active [`TransformMethod`] from `host`.
pub fn active_transform_method(
    host: &mut dyn GeoTiffHost,
) -> Result<TransformMethod, GeoTiffError> {
    let mut mat_buf = [0.0f64; 16];
    if let Some(mat_len) = host.get_double_tag_into(tags::TIFFTAG_GEOTRANSMATRIX, &mut mat_buf)? {
        if mat_len != 16 {
            return Err(GeoTiffError::CorruptDirectory(format!(
                "ModelTransformationTag must have 16 doubles, got {mat_len}"
            )));
        }
        ensure_all_finite(&mat_buf, "ModelTransformationTag")?;
        return Ok(TransformMethod::ModelTransformation(mat_buf));
    }

    let mut scale_buf = [0.0f64; 3];
    let scale_len_opt = host.get_double_tag_into(tags::TIFFTAG_GEOPIXELSCALE, &mut scale_buf)?;
    let mut tie_buf = [0.0f64; 18];
    let tie_len_opt = host.get_double_tag_into(tags::TIFFTAG_GEOTIEPOINTS, &mut tie_buf)?;

    if let (Some(scale_len), Some(tie_len)) = (scale_len_opt, tie_len_opt) {
        if scale_len < 3 {
            return Err(GeoTiffError::CorruptDirectory(format!(
                "ModelPixelScaleTag must have >= 3 doubles, got {scale_len}"
            )));
        }
        if tie_len < 6 || tie_len % 6 != 0 {
            return Err(GeoTiffError::CorruptDirectory(format!(
                "ModelTiepointTag must have 6*N (>=6) doubles, got {tie_len}"
            )));
        }
        ensure_all_finite(&scale_buf, "ModelPixelScaleTag")?;
        ensure_all_finite(&tie_buf[..6], "ModelTiepointTag")?;
        return Ok(TransformMethod::PixelScaleAndTiepoint {
            scale: scale_buf,
            tiepoint: [
                tie_buf[0], tie_buf[1], tie_buf[2], tie_buf[3], tie_buf[4], tie_buf[5],
            ],
        });
    }

    if let Some(tie_len) = tie_len_opt {
        if tie_len == 0 || tie_len % 6 != 0 {
            return Err(GeoTiffError::CorruptDirectory(format!(
                "ModelTiepointTag must have 6*N doubles, got {tie_len}"
            )));
        }
        let n_ties = tie_len / 6;
        if tie_len <= tie_buf.len() {
            let ties = &tie_buf[..tie_len];
            ensure_all_finite(ties, "ModelTiepointTag")?;
            if n_ties < 3 {
                return Err(GeoTiffError::InsufficientTiepoints(n_ties));
            }
            return fit_multi_tiepoint_affine(ties);
        }
        if let Some(TagData::Double(ties)) = host.get_tag(tags::TIFFTAG_GEOTIEPOINTS)? {
            ensure_all_finite(&ties, "ModelTiepointTag")?;
            return fit_multi_tiepoint_affine(&ties);
        }
    }

    Err(GeoTiffError::MissingGeoreference)
}

/// Transforms 2D raster coordinates `(x, y)` to PCS coordinates `(X, Y)` (`GTIFImageToPCS`).
pub fn image_to_pcs(
    host: &mut dyn GeoTiffHost,
    x: f64,
    y: f64,
) -> Result<(f64, f64), GeoTiffError> {
    ensure_finite_pair(x, y, "image coordinates")?;
    let method = active_transform_method(host)?;
    let (px, py) = match method {
        // Per GeoTIFF 1.0 §2.6.1 / OGC 1.1 §7.2.4 / libgeotiff geo_trans.c, 2D
        // ModelTransformationTag is evaluated as a pure 2D affine transform (row 4 ignored).
        TransformMethod::ModelTransformation(m) => {
            (m[0] * x + m[1] * y + m[3], m[4] * x + m[5] * y + m[7])
        }
        TransformMethod::PixelScaleAndTiepoint { scale, tiepoint } => (
            tiepoint[3] + (x - tiepoint[0]) * scale[0],
            tiepoint[4] - (y - tiepoint[1]) * scale[1],
        ),
        TransformMethod::MultiTiepointAffine { origin, coeffs, .. } => {
            let di = x - origin[0];
            let dj = y - origin[1];
            (
                origin[2] + coeffs[0] * di + coeffs[1] * dj,
                origin[3] + coeffs[2] * di + coeffs[3] * dj,
            )
        }
    };
    ensure_finite_pair(px, py, "PCS output coordinates")?;
    Ok((px, py))
}

/// Transforms 2D PCS coordinates `(x, y)` back to raster coordinates `(i, j)` (`GTIFPCSToImage`).
pub fn pcs_to_image(
    host: &mut dyn GeoTiffHost,
    x: f64,
    y: f64,
) -> Result<(f64, f64), GeoTiffError> {
    ensure_finite_pair(x, y, "PCS coordinates")?;
    let method = active_transform_method(host)?;
    let (ix, iy) = match method {
        TransformMethod::ModelTransformation(mat) => solve_2x2(
            mat[0],
            mat[1],
            mat[4],
            mat[5],
            x - mat[3],
            y - mat[7],
            "2D affine matrix is singular",
        )?,
        TransformMethod::PixelScaleAndTiepoint { scale, tiepoint } => {
            if scale[0] == 0.0 || scale[1] == 0.0 {
                return Err(GeoTiffError::SingularMatrix(
                    "ModelPixelScaleTag has zero X or Y scale",
                ));
            }
            (
                tiepoint[0] + (x - tiepoint[3]) / scale[0],
                tiepoint[1] - (y - tiepoint[4]) / scale[1],
            )
        }
        TransformMethod::MultiTiepointAffine { origin, coeffs, .. } => {
            let [a1, a2, b1, b2] = coeffs;
            let dx = x - origin[2];
            let dy = y - origin[3];
            let (di, dj) = solve_2x2(a1, a2, b1, b2, dx, dy, "tiepoint affine inverse")?;
            (origin[0] + di, origin[1] + dj)
        }
    };
    ensure_finite_pair(ix, iy, "image output coordinates")?;
    Ok((ix, iy))
}

/// Transforms 3D raster coordinates `(x, y, z)` to PCS `(X, Y, Z)`.
pub fn image_to_pcs_3d(
    host: &mut dyn GeoTiffHost,
    x: f64,
    y: f64,
    z: f64,
) -> Result<(f64, f64, f64), GeoTiffError> {
    ensure_all_finite(&[x, y, z], "3D image coordinates")?;
    match active_transform_method(host)? {
        TransformMethod::ModelTransformation(mat) => {
            let denom = mat[12] * x + mat[13] * y + mat[14] * z + mat[15];
            let row4_scale = mat[12]
                .abs()
                .max(mat[13].abs())
                .max(mat[14].abs())
                .max(mat[15].abs());
            if row4_scale == 0.0 || !denom.is_finite() || denom.abs() <= SINGULAR_EPS * row4_scale {
                return Err(GeoTiffError::SingularMatrix(
                    "4x4 homogeneous denominator w is zero",
                ));
            }
            let out = (
                (mat[0] * x + mat[1] * y + mat[2] * z + mat[3]) / denom,
                (mat[4] * x + mat[5] * y + mat[6] * z + mat[7]) / denom,
                (mat[8] * x + mat[9] * y + mat[10] * z + mat[11]) / denom,
            );
            ensure_all_finite(&[out.0, out.1, out.2], "3D PCS output")?;
            Ok(out)
        }
        TransformMethod::PixelScaleAndTiepoint { scale, tiepoint } => {
            let out = (
                tiepoint[3] + (x - tiepoint[0]) * scale[0],
                tiepoint[4] - (y - tiepoint[1]) * scale[1],
                tiepoint[5] + (z - tiepoint[2]) * scale[2],
            );
            ensure_all_finite(&[out.0, out.1, out.2], "3D PCS output")?;
            Ok(out)
        }
        TransformMethod::MultiTiepointAffine { .. } => {
            let (px, py) = image_to_pcs(host, x, y)?;
            Ok((px, py, z))
        }
    }
}

/// Transforms 3D PCS coordinates `(x, y, z)` back to raster `(i, j, k)` using full 4x4 inversion
/// when `ModelTransformationTag` is active.
pub fn pcs_to_image_3d(
    host: &mut dyn GeoTiffHost,
    x: f64,
    y: f64,
    z: f64,
) -> Result<(f64, f64, f64), GeoTiffError> {
    ensure_all_finite(&[x, y, z], "3D PCS coordinates")?;
    match active_transform_method(host)? {
        TransformMethod::ModelTransformation(mat) => {
            let inv = invert_4x4(mat)?;
            let denom = inv[12] * x + inv[13] * y + inv[14] * z + inv[15];
            let row4_scale = inv[12]
                .abs()
                .max(inv[13].abs())
                .max(inv[14].abs())
                .max(inv[15].abs());
            if row4_scale == 0.0 || !denom.is_finite() || denom.abs() <= SINGULAR_EPS * row4_scale {
                return Err(GeoTiffError::SingularMatrix(
                    "4x4 inverse homogeneous denominator w is zero",
                ));
            }
            let out = (
                (inv[0] * x + inv[1] * y + inv[2] * z + inv[3]) / denom,
                (inv[4] * x + inv[5] * y + inv[6] * z + inv[7]) / denom,
                (inv[8] * x + inv[9] * y + inv[10] * z + inv[11]) / denom,
            );
            ensure_all_finite(&[out.0, out.1, out.2], "3D image output")?;
            Ok(out)
        }
        TransformMethod::PixelScaleAndTiepoint { scale, tiepoint } => {
            if scale[0] == 0.0 || scale[1] == 0.0 || scale[2] == 0.0 {
                return Err(GeoTiffError::SingularMatrix(
                    "ModelPixelScaleTag has zero X, Y, or Z scale",
                ));
            }
            let out = (
                tiepoint[0] + (x - tiepoint[3]) / scale[0],
                tiepoint[1] - (y - tiepoint[4]) / scale[1],
                tiepoint[2] + (z - tiepoint[5]) / scale[2],
            );
            ensure_all_finite(&[out.0, out.1, out.2], "3D image output")?;
            Ok(out)
        }
        TransformMethod::MultiTiepointAffine { .. } => {
            let (ix, iy) = pcs_to_image(host, x, y)?;
            Ok((ix, iy, z))
        }
    }
}

/// Transforms integer pixel center `(col, row)` to PCS respecting `GTRasterTypeGeoKey`
/// (`+0.5` offset under `PixelIsArea`, `0.0` under `PixelIsPoint`).
pub fn pixel_center_to_pcs(
    gtif: &mut GeoTiff<'_>,
    col: f64,
    row: f64,
) -> Result<(f64, f64), GeoTiffError> {
    let shift = raster_type(gtif).center_offset();
    image_to_pcs(gtif.host_mut(), col + shift, row + shift)
}

/// Transforms PCS `(x, y)` to continuous pixel-center indices respecting `GTRasterTypeGeoKey`.
pub fn pcs_to_pixel_center(
    gtif: &mut GeoTiff<'_>,
    x: f64,
    y: f64,
) -> Result<(f64, f64), GeoTiffError> {
    let shift = raster_type(gtif).center_offset();
    let (ix, iy) = pcs_to_image(gtif.host_mut(), x, y)?;
    Ok((ix - shift, iy - shift))
}

/// Inverts a row-major 4x4 matrix via equilibrated Gauss-Jordan elimination with partial pivoting.
///
/// For affine matrices (`m[12..15] == 0 && m[15] != 0`), inverts the 3x3 linear block separately
/// from translation so large offsets cannot contaminate the singularity check or conditioning.
pub fn invert_4x4(m: [f64; 16]) -> Result<[f64; 16], GeoTiffError> {
    ensure_all_finite(&m, "4x4 matrix")?;
    let inv = if m[12] == 0.0 && m[13] == 0.0 && m[14] == 0.0 && m[15] != 0.0 {
        let linear_block = [
            m[0], m[1], m[2], 0.0, //
            m[4], m[5], m[6], 0.0, //
            m[8], m[9], m[10], 0.0, //
            0.0, 0.0, 0.0, 1.0,
        ];
        let mut inv = invert_4x4_equilibrated(linear_block)?;
        let inv_s = 1.0 / m[15];
        inv[3] = -(inv[0] * m[3] + inv[1] * m[7] + inv[2] * m[11]) * inv_s;
        inv[7] = -(inv[4] * m[3] + inv[5] * m[7] + inv[6] * m[11]) * inv_s;
        inv[11] = -(inv[8] * m[3] + inv[9] * m[7] + inv[10] * m[11]) * inv_s;
        inv[15] = inv_s;
        inv
    } else {
        invert_4x4_equilibrated(m)?
    };
    ensure_all_finite(&inv, "4x4 inverse")?;
    Ok(inv)
}

fn invert_4x4_equilibrated(m: [f64; 16]) -> Result<[f64; 16], GeoTiffError> {
    let mut col_inv = [0.0f64; 4];
    for c in 0..4 {
        let mut col_max = 0.0f64;
        for r in 0..4 {
            col_max = col_max.max(m[r * 4 + c].abs());
        }
        if col_max == 0.0 {
            return Err(GeoTiffError::SingularMatrix("4x4 matrix is singular"));
        }
        col_inv[c] = 1.0 / col_max;
    }

    let mut a = [[0.0f64; 8]; 4];
    for r in 0..4 {
        let mut row_max = 0.0f64;
        for c in 0..4 {
            let scaled = m[r * 4 + c] * col_inv[c];
            a[r][c] = scaled;
            row_max = row_max.max(scaled.abs());
        }
        if row_max == 0.0 {
            return Err(GeoTiffError::SingularMatrix("4x4 matrix is singular"));
        }
        a[r][4 + r] = 1.0;
        let row_inv = 1.0 / row_max;
        for elem in &mut a[r] {
            *elem *= row_inv;
        }
    }

    for col in 0..4 {
        let mut pivot_row = col;
        let mut pivot_val = a[col][col].abs();
        for (r, row) in a.iter().enumerate().skip(col + 1) {
            let cand = row[col].abs();
            if cand > pivot_val {
                pivot_val = cand;
                pivot_row = r;
            }
        }
        if pivot_val.partial_cmp(&SINGULAR_EPS) != Some(core::cmp::Ordering::Greater) {
            return Err(GeoTiffError::SingularMatrix("4x4 matrix is singular"));
        }
        if pivot_row != col {
            a.swap(col, pivot_row);
        }
        let inv_diag = 1.0 / a[col][col];
        for elem in &mut a[col] {
            *elem *= inv_diag;
        }
        for r in 0..4 {
            if r == col {
                continue;
            }
            let factor = a[r][col];
            if factor != 0.0 {
                let pivot_row_vals = a[col];
                for (dst, &src) in a[r].iter_mut().zip(&pivot_row_vals) {
                    *dst -= factor * src;
                }
            }
        }
    }

    let mut inv = [0.0f64; 16];
    for r in 0..4 {
        for c in 0..4 {
            inv[r * 4 + c] = a[r][4 + c] * col_inv[r];
        }
    }
    Ok(inv)
}

fn invert_sym_2x2(a00: f64, a01: f64, a11: f64) -> Result<(f64, f64, f64), GeoTiffError> {
    let det = a00 * a11 - a01 * a01;
    let scale = a00.abs().max(a01.abs()).max(a11.abs());
    if scale == 0.0 || !det.is_finite() || det.abs() <= SINGULAR_EPS * scale * scale {
        return Err(GeoTiffError::SingularMatrix("collinear tiepoints"));
    }
    let inv_det = 1.0 / det;
    Ok((a11 * inv_det, -a01 * inv_det, a00 * inv_det))
}

#[allow(clippy::too_many_arguments)]
fn solve_2x2(
    a00: f64,
    a01: f64,
    a10: f64,
    a11: f64,
    rhs0: f64,
    rhs1: f64,
    ctx: &'static str,
) -> Result<(f64, f64), GeoTiffError> {
    let det = a00 * a11 - a01 * a10;
    let scale = a00.abs().max(a01.abs()).max(a10.abs()).max(a11.abs());
    if scale == 0.0 || !det.is_finite() || det.abs() <= SINGULAR_EPS * scale * scale {
        return Err(GeoTiffError::SingularMatrix(ctx));
    }
    let x0 = (rhs0 * a11 - a01 * rhs1) / det;
    let x1 = (a00 * rhs1 - rhs0 * a10) / det;
    Ok((x0, x1))
}

#[allow(clippy::cast_precision_loss)]
fn fit_multi_tiepoint_affine(ties: &[f64]) -> Result<TransformMethod, GeoTiffError> {
    let n = ties.len() / 6;
    let nf = n as f64;
    let (mut sum_i, mut sum_j, mut sum_x, mut sum_y) = (0.0, 0.0, 0.0, 0.0);
    for chunk in ties.chunks_exact(6) {
        sum_i += chunk[0];
        sum_j += chunk[1];
        sum_x += chunk[3];
        sum_y += chunk[4];
    }
    let mean_i = sum_i / nf;
    let mean_j = sum_j / nf;
    let mean_x = sum_x / nf;
    let mean_y = sum_y / nf;
    ensure_all_finite(
        &[mean_i, mean_j, mean_x, mean_y],
        "multi-tiepoint affine fit",
    )?;

    let (mut s_ii, mut s_ij, mut s_jj) = (0.0, 0.0, 0.0);
    let (mut s_ix, mut s_jx, mut s_iy, mut s_jy) = (0.0, 0.0, 0.0, 0.0);
    for chunk in ties.chunks_exact(6) {
        let di = chunk[0] - mean_i;
        let dj = chunk[1] - mean_j;
        let dx = chunk[3] - mean_x;
        let dy = chunk[4] - mean_y;
        s_ii += di * di;
        s_ij += di * dj;
        s_jj += dj * dj;
        s_ix += di * dx;
        s_jx += dj * dx;
        s_iy += di * dy;
        s_jy += dj * dy;
    }

    let (inv00, inv01, inv11) = invert_sym_2x2(s_ii, s_ij, s_jj)?;
    let a1 = inv00 * s_ix + inv01 * s_jx;
    let a2 = inv01 * s_ix + inv11 * s_jx;
    let b1 = inv00 * s_iy + inv01 * s_jy;
    let b2 = inv01 * s_iy + inv11 * s_jy;

    let mut sq_err = 0.0;
    for chunk in ties.chunks_exact(6) {
        let di = chunk[0] - mean_i;
        let dj = chunk[1] - mean_j;
        let ex = (mean_x + a1 * di + a2 * dj) - chunk[3];
        let ey = (mean_y + b1 * di + b2 * dj) - chunk[4];
        sq_err += ex * ex + ey * ey;
    }
    let residual_rms = (sq_err / nf).sqrt();
    ensure_all_finite(&[a1, a2, b1, b2, residual_rms], "multi-tiepoint affine fit")?;

    Ok(TransformMethod::MultiTiepointAffine {
        origin: [mean_i, mean_j, mean_x, mean_y],
        coeffs: [a1, a2, b1, b2],
        residual_rms,
    })
}

fn ensure_finite_pair(x: f64, y: f64, ctx: &'static str) -> Result<(), GeoTiffError> {
    if !x.is_finite() || !y.is_finite() {
        return Err(GeoTiffError::NonFiniteValue(ctx));
    }
    Ok(())
}

fn ensure_all_finite(vals: &[f64], ctx: &'static str) -> Result<(), GeoTiffError> {
    if vals.iter().any(|v| !v.is_finite()) {
        return Err(GeoTiffError::NonFiniteValue(ctx));
    }
    Ok(())
}
