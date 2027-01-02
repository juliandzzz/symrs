//! Dense numerical kernels for real and complex binary64 matrices.
//! In-place decompositions may leave partial factors on failure.

mod cholesky;
mod eigen;
mod lu;
mod products;
mod qr;
mod scalar;

pub use super::normal_forms::numeric_decompositions::NumericDecompositionError;
use super::{DenseMatrix, MatrixView, MatrixViewMut};
pub use cholesky::*;
pub use eigen::*;
pub use lu::{Lu, PivotArithmetic, orthonormal_image};
pub use products::*;
pub use qr::*;
pub use scalar::{Complex64, Scalar};

fn validate<T: Scalar>(matrix: MatrixView<T>) -> Result<(), NumericDecompositionError> {
    symrs_core::check_cancelled()?;
    for (chunk, values) in matrix.as_slice().chunks(4096).enumerate() {
        symrs_core::check_cancelled()?;
        if let Some(i) = values.iter().position(|v| !v.is_finite()) {
            let offset = chunk * 4096 + i;
            return Err(NumericDecompositionError::NonFiniteInput {
                row: offset / matrix.cols(),
                col: offset % matrix.cols(),
            });
        }
    }
    Ok(())
}

fn validate_square<T: Scalar>(matrix: MatrixView<T>) -> Result<usize, NumericDecompositionError> {
    if matrix.rows() != matrix.cols() {
        return Err(NumericDecompositionError::NotSquare {
            rows: matrix.rows(),
            cols: matrix.cols(),
        });
    }
    validate(matrix)?;
    Ok(matrix.rows())
}
