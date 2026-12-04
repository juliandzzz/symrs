//! Exact 2×2 formulas for rational inputs and checked floating-point decompositions.

use thiserror::Error;

use super::matrix::{DenseMatrix, MatrixShapeError};

#[path = "numeric_exact_2x2.rs"]
mod exact_2x2;
#[path = "numeric_real_schur.rs"]
mod real_schur;
#[path = "numeric_thin_svd.rs"]
mod thin_svd;

pub use exact_2x2::{
    ExactDecompositionError, ExactRealSchur, ExactSvd, exact_real_schur_2x2, exact_svd_2x2,
};
pub use real_schur::{RealSchur, real_schur};
pub use thin_svd::{ThinSvd, thin_svd};

/// Acceptance tolerances and iteration budget for approximate decompositions.
#[derive(Clone, Copy, Debug)]
pub struct DecompositionOptions {
    residual_tolerance: f64,
    orthogonality_tolerance: f64,
    max_iterations: usize,
}

impl Default for DecompositionOptions {
    fn default() -> Self {
        Self {
            residual_tolerance: 1e-12,
            orthogonality_tolerance: 1e-12,
            max_iterations: 100,
        }
    }
}

impl DecompositionOptions {
    /// Sets the maximum relative Frobenius reconstruction residual.
    #[must_use]
    pub const fn with_residual_tolerance(mut self, tolerance: f64) -> Self {
        self.residual_tolerance = tolerance;
        self
    }

    /// Sets the maximum Frobenius defect of an orthonormal factor.
    #[must_use]
    pub const fn with_orthogonality_tolerance(mut self, tolerance: f64) -> Self {
        self.orthogonality_tolerance = tolerance;
        self
    }

    /// Caps Schur QR steps between deflations, or SVD Jacobi sweeps in total.
    /// Zero permits only an input requiring no such steps.
    #[must_use]
    pub const fn with_max_iterations(mut self, iterations: usize) -> Self {
        self.max_iterations = iterations;
        self
    }

    fn validate(self) -> Result<(), NumericDecompositionError> {
        if [self.residual_tolerance, self.orthogonality_tolerance]
            .into_iter()
            .all(|tolerance| tolerance.is_finite() && tolerance >= 0.0)
        {
            Ok(())
        } else {
            Err(NumericDecompositionError::InvalidTolerance)
        }
    }

    fn check_accuracy(
        self,
        accuracy: DecompositionAccuracy,
    ) -> Result<DecompositionAccuracy, NumericDecompositionError> {
        if accuracy.relative_residual <= self.residual_tolerance
            && accuracy.orthogonality_error <= self.orthogonality_tolerance
        {
            Ok(accuracy)
        } else {
            Err(NumericDecompositionError::AccuracyNotMet {
                accuracy,
                residual_tolerance: self.residual_tolerance,
                orthogonality_tolerance: self.orthogonality_tolerance,
            })
        }
    }
}

/// Measured floating-point errors of the returned factors, not exact certificates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DecompositionAccuracy {
    /// `‖A − reconstructed A‖_F / ‖A‖_F`, with denominator one for zero input.
    pub relative_residual: f64,
    /// The largest `‖QᵀQ − I‖_F` among the (column-wise) orthonormal factors.
    pub orthogonality_error: f64,
}

/// Input, convergence, representation, or accuracy failure in a numeric decomposition.
#[derive(Clone, Copy, Debug, Error, PartialEq)]
#[non_exhaustive]
pub enum NumericDecompositionError {
    #[error("real Schur decomposition requires a square matrix, got {rows} × {cols}")]
    NotSquare { rows: usize, cols: usize },
    #[error("input entry ({row}, {col}) is not finite")]
    NonFiniteInput { row: usize, col: usize },
    #[error("decomposition tolerances must be finite and nonnegative")]
    InvalidTolerance,
    #[error("decomposition did not converge within its iteration limit ({limit})")]
    NonConvergence { limit: usize },
    #[error("decomposition factors contain a non-finite value")]
    NonFiniteFactor,
    #[error(
        "decomposition accuracy {accuracy:?} exceeds tolerances ({residual_tolerance}, {orthogonality_tolerance})"
    )]
    AccuracyNotMet {
        accuracy: DecompositionAccuracy,
        residual_tolerance: f64,
        orthogonality_tolerance: f64,
    },
    #[error(transparent)]
    Shape(#[from] MatrixShapeError),
}

/// Scale at which to compute and verify the factors. Dividing by the maximum
/// magnitude (rather than multiplying by its reciprocal) admits subnormals.
fn input_scale(matrix: &DenseMatrix<f64>) -> Result<f64, NumericDecompositionError> {
    let mut scale: f64 = 0.0;
    for (index, &value) in matrix.as_slice().iter().enumerate() {
        if !value.is_finite() {
            return Err(NumericDecompositionError::NonFiniteInput {
                row: index / matrix.cols(),
                col: index % matrix.cols(),
            });
        }
        scale = scale.max(value.abs());
    }
    Ok(if scale == 0.0 { 1.0 } else { scale })
}

fn require_finite(entries: &[f64]) -> Result<(), NumericDecompositionError> {
    if entries.iter().all(|value| value.is_finite()) {
        Ok(())
    } else {
        Err(NumericDecompositionError::NonFiniteFactor)
    }
}

fn reconstruction_residual(
    input: &DenseMatrix<f64>,
    scale: f64,
    mut reconstruct_scaled: impl FnMut(usize, usize) -> f64,
) -> f64 {
    let mut residual: f64 = 0.0;
    let mut norm: f64 = 0.0;
    for (index, &entry) in input.as_slice().iter().enumerate() {
        let scaled = entry / scale;
        let reconstructed = reconstruct_scaled(index / input.cols(), index % input.cols());
        residual = residual.hypot(scaled - reconstructed);
        norm = norm.hypot(scaled);
    }
    residual / if norm == 0.0 { 1.0 } else { norm }
}

fn orthogonality_error(factor: &DenseMatrix<f64>) -> f64 {
    let mut norm: f64 = 0.0;
    for i in 0..factor.cols() {
        for j in 0..=i {
            let dot = (0..factor.rows()).fold(0.0, |sum, row| {
                factor[(row, i)].mul_add(factor[(row, j)], sum)
            });
            let defect = if i == j {
                dot - 1.0
            } else {
                dot * std::f64::consts::SQRT_2
            };
            norm = norm.hypot(defect);
        }
    }
    norm
}

#[cfg(test)]
#[path = "numeric_decomposition_tests.rs"]
mod tests;
