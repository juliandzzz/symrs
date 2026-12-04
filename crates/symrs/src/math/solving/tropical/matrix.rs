use num_rational::BigRational;
use symrs_algebra::linear::normal_forms::{DenseMatrix, MatrixShapeError};
use thiserror::Error;

use super::scalar::{Tropical, orient};

/// Bounds the order of the finite matrix algorithms and each product dimension.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TropicalMatrixLimits {
    max_dimension: usize,
}

impl Default for TropicalMatrixLimits {
    fn default() -> Self {
        Self { max_dimension: 64 }
    }
}

impl TropicalMatrixLimits {
    #[must_use]
    pub const fn with_max_dimension(mut self, max_dimension: usize) -> Self {
        self.max_dimension = max_dimension;
        self
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Error)]
pub enum TropicalMatrixError {
    #[error(transparent)]
    Shape(#[from] MatrixShapeError),
    #[error("tropical matrix requires a positive dimension limit")]
    ZeroDimensionLimit,
    #[error("tropical matrix shape {rows} × {cols} exceeds dimension limit {limit}")]
    DimensionLimit {
        rows: usize,
        cols: usize,
        limit: usize,
    },
    #[error("tropical matrix operation requires a square matrix, got {rows} × {cols}")]
    NonSquare { rows: usize, cols: usize },
}

/// A dense min-plus or max-plus matrix, with row-major semiring entries.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TropicalMatrix<const MAX: bool> {
    entries: DenseMatrix<Tropical<MAX>>,
}

impl<const MAX: bool> TropicalMatrix<MAX> {
    pub fn new(
        rows: usize,
        cols: usize,
        entries: Vec<Tropical<MAX>>,
        limits: TropicalMatrixLimits,
    ) -> Result<Self, TropicalMatrixError> {
        let limit = limits.max_dimension;
        if limit == 0 {
            return Err(TropicalMatrixError::ZeroDimensionLimit);
        }
        if rows > limit || cols > limit {
            return Err(TropicalMatrixError::DimensionLimit { rows, cols, limit });
        }
        Ok(Self {
            entries: DenseMatrix::new(rows, cols, entries)?,
        })
    }

    #[must_use]
    pub const fn as_dense(&self) -> &DenseMatrix<Tropical<MAX>> {
        &self.entries
    }

    pub fn multiply(&self, rhs: &Self) -> Result<Self, TropicalMatrixError> {
        Ok(Self {
            entries: self.entries.multiply(&rhs.entries)?,
        })
    }

    pub(super) fn minimization_weights(
        &self,
    ) -> Result<DenseMatrix<Option<BigRational>>, TropicalMatrixError> {
        let rows = self.entries.rows();
        let cols = self.entries.cols();
        if rows != cols {
            return Err(TropicalMatrixError::NonSquare { rows, cols });
        }
        Ok(DenseMatrix::from_fn(rows, cols, |i, j| {
            self.entries[(i, j)].as_finite().cloned().map(orient::<MAX>)
        })?)
    }
}
