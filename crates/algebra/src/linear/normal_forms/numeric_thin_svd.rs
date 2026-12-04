//! Economy SVD by one-sided Jacobi rotations on the input, without forming a Gram matrix.

use super::{
    DecompositionAccuracy, DecompositionOptions, DenseMatrix, NumericDecompositionError,
    input_scale, orthogonality_error, reconstruction_residual, require_finite,
};

/// Approximate thin SVD, `A ≈ U diag(σ) Vᵀ`.
#[derive(Clone, Debug, PartialEq)]
pub struct ThinSvd {
    /// `m × min(m, n)` matrix with approximately orthonormal columns.
    pub u: DenseMatrix<f64>,
    /// Nonnegative approximations in descending order.
    pub singular_values: Vec<f64>,
    /// `min(m, n) × n` matrix with approximately orthonormal rows.
    pub v_t: DenseMatrix<f64>,
    /// Errors measured against the input from the returned factors.
    pub accuracy: DecompositionAccuracy,
}

/// Computes a checked thin singular value decomposition of a finite real matrix.
///
/// The checks are normwise: they do not bound the relative errors of individual
/// singular values, nor do zeros determine an exact rank.
pub fn thin_svd(
    input: &DenseMatrix<f64>,
    options: DecompositionOptions,
) -> Result<ThinSvd, NumericDecompositionError> {
    options.validate()?;
    let scale = input_scale(input)?;
    let size = input.rows().min(input.cols());
    let wide = input.rows() < input.cols();
    let mut columns = DenseMatrix::from_fn(size, input.rows().max(input.cols()), |i, j| {
        (if wide { input[(i, j)] } else { input[(j, i)] }) / scale
    })?;
    let mut right_t = DenseMatrix::from_fn(size, size, |i, j| f64::from(i == j))?;
    let norms = jacobi_sweeps(&mut columns, &mut right_t, options.max_iterations)?;

    let mut order: Vec<_> = (0..size).collect();
    order.sort_by(|&i, &j| {
        norms[j]
            .at_scale(scale)
            .total_cmp(&norms[i].at_scale(scale))
            .then_with(|| norms[i].is_zero().cmp(&norms[j].is_zero()))
    });
    let singular_values: Vec<_> = order.iter().map(|&i| norms[i].at_scale(scale)).collect();
    require_finite(&singular_values)?;
    let left = left_basis(&columns, &norms, &order)?;
    let right = DenseMatrix::from_fn(size, size, |i, j| right_t[(order[j], i)])?;
    require_finite(left.as_slice())?;
    require_finite(right.as_slice())?;

    let orthogonality_error = orthogonality_error(&left).max(orthogonality_error(&right));
    let (u, v_t) = if wide {
        (right, left.transpose())
    } else {
        (left, right.transpose())
    };
    // Measure using the rescaled (and rounded) singular values that actually leave this API.
    let normalized_values: Vec<_> = singular_values.iter().map(|value| value / scale).collect();
    let relative_residual = reconstruction_residual(input, scale, |row, col| {
        normalized_values
            .iter()
            .enumerate()
            .fold(0.0, |sum, (i, &sigma)| {
                (u[(row, i)] * sigma).mul_add(v_t[(i, col)], sum)
            })
    });
    let accuracy = options.check_accuracy(DecompositionAccuracy {
        relative_residual,
        orthogonality_error,
    })?;
    Ok(ThinSvd {
        u,
        singular_values,
        v_t,
        accuracy,
    })
}

fn jacobi_sweeps(
    columns: &mut DenseMatrix<f64>,
    right_t: &mut DenseMatrix<f64>,
    limit: usize,
) -> Result<Vec<RowNorm>, NumericDecompositionError> {
    let mut norms: Vec<_> = (0..columns.rows()).map(|i| row_norm(columns, i)).collect();
    let orthogonal = 8.0 * f64::EPSILON;
    for sweep in 0..=limit {
        let mut rotated = false;
        for p in 0..columns.rows() {
            for q in p + 1..columns.rows() {
                if norms[p].is_zero() || norms[q].is_zero() {
                    continue;
                }
                let correlation = (0..columns.cols()).fold(0.0, |sum, k| {
                    norms[p]
                        .normalize(columns[(p, k)])
                        .mul_add(norms[q].normalize(columns[(q, k)]), sum)
                });
                if correlation.abs() <= orthogonal {
                    continue;
                }
                if sweep == limit {
                    return Err(NumericDecompositionError::NonConvergence { limit });
                }
                let p_norm = norms[p].at_scale(1.0);
                let q_norm = norms[q].at_scale(1.0);
                let (cosine, sine) = jacobi_rotation(p_norm, q_norm, correlation);
                if p_norm.min(q_norm) < f64::MIN_POSITIVE || sine == 0.0 {
                    // A correlated subnormal direction cannot be reliably rotated
                    // in the scaled workspace. Deflate it; reconstruction is still checked.
                    let smaller = if p_norm < q_norm { p } else { q };
                    norms[smaller] = RowNorm::ZERO;
                    for k in 0..columns.cols() {
                        columns[(smaller, k)] = 0.0;
                    }
                } else {
                    rotate_rows(columns, p, q, cosine, sine);
                    rotate_rows(right_t, p, q, cosine, sine);
                    norms[p] = row_norm(columns, p);
                    norms[q] = row_norm(columns, q);
                }
                rotated = true;
            }
        }
        if !rotated {
            return Ok(norms);
        }
    }
    unreachable!("the final sweep returns before any rotation")
}

fn jacobi_rotation(p_norm: f64, q_norm: f64, correlation: f64) -> (f64, f64) {
    let ratio = p_norm.min(q_norm) / p_norm.max(q_norm);
    let gamma = ratio * correlation;
    let half_difference = 0.5 * (1.0 - ratio) * (1.0 + ratio);
    let delta = if q_norm >= p_norm {
        half_difference
    } else {
        -half_difference
    };
    let tangent = if delta == 0.0 {
        1.0_f64.copysign(gamma)
    } else {
        gamma / (delta + delta.hypot(gamma).copysign(delta))
    };
    let cosine = 1.0_f64.hypot(tangent).recip();
    (cosine, cosine * tangent)
}

fn rotate_rows(matrix: &mut DenseMatrix<f64>, p: usize, q: usize, cosine: f64, sine: f64) {
    for col in 0..matrix.cols() {
        let x = matrix[(p, col)];
        let y = matrix[(q, col)];
        matrix[(p, col)] = (-sine).mul_add(y, cosine * x);
        matrix[(q, col)] = sine.mul_add(x, cosine * y);
    }
}

fn row_norm(matrix: &DenseMatrix<f64>, row: usize) -> RowNorm {
    let scale = (0..matrix.cols()).fold(0.0_f64, |scale, col| scale.max(matrix[(row, col)].abs()));
    if scale == 0.0 {
        return RowNorm::ZERO;
    }
    let unit_norm = (0..matrix.cols())
        .fold(0.0, |sum, col| {
            let entry = matrix[(row, col)] / scale;
            entry.mul_add(entry, sum)
        })
        .sqrt();
    RowNorm { scale, unit_norm }
}

fn left_basis(
    columns: &DenseMatrix<f64>,
    norms: &[RowNorm],
    order: &[usize],
) -> Result<DenseMatrix<f64>, NumericDecompositionError> {
    let mut left = DenseMatrix::from_fn(columns.cols(), columns.rows(), |row, col| {
        let norm = norms[order[col]];
        if norm.is_zero() {
            0.0
        } else {
            norm.normalize(columns[(order[col], row)])
        }
    })?;
    let independent = order.partition_point(|&i| !norms[i].is_zero());
    for col in independent..left.cols() {
        complete_column(&mut left, col);
    }
    Ok(left)
}

fn complete_column(basis: &mut DenseMatrix<f64>, col: usize) {
    // Select the coordinate axis with largest projection into the complement.
    let pivot = (0..basis.rows())
        .map(|row| (row, (0..col).map(|k| basis[(row, k)].powi(2)).sum::<f64>()))
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .expect("a basis with an incomplete column has a nonzero row count")
        .0;
    basis[(pivot, col)] = 1.0;
    for _ in 0..2 {
        for k in 0..col {
            let projection = (0..basis.rows()).fold(0.0, |sum, row| {
                basis[(row, k)].mul_add(basis[(row, col)], sum)
            });
            for row in 0..basis.rows() {
                basis[(row, col)] = (-projection).mul_add(basis[(row, k)], basis[(row, col)]);
            }
        }
    }
    let norm = (0..basis.rows()).fold(0.0_f64, |norm, row| norm.hypot(basis[(row, col)]));
    for row in 0..basis.rows() {
        basis[(row, col)] /= norm;
    }
}

/// Keep the norm factored: a rounded subnormal norm may be too inaccurate
/// to normalize its own direction.
#[derive(Clone, Copy)]
struct RowNorm {
    scale: f64,
    unit_norm: f64,
}

impl RowNorm {
    const ZERO: Self = Self {
        scale: 0.0,
        unit_norm: 1.0,
    };

    fn is_zero(self) -> bool {
        self.scale == 0.0
    }

    fn normalize(self, value: f64) -> f64 {
        (value / self.scale) / self.unit_norm
    }

    fn at_scale(self, input_scale: f64) -> f64 {
        // Apply the factor greater than one first, avoiding intermediate underflow.
        if input_scale >= 1.0 {
            (self.scale * input_scale) * self.unit_norm
        } else {
            (self.scale * self.unit_norm) * input_scale
        }
    }
}
