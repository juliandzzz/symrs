use thiserror::Error;

use super::matrix::MatrixShapeError;

/// Deterministic work and storage bounds for exact Hermite and Smith reduction.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NormalFormLimits {
    max_matrix_entries: usize,
    max_operations: usize,
    max_coefficient_bits: u64,
    max_polynomial_degree: usize,
}

impl NormalFormLimits {
    /// Caps the number of entries per exact matrix, including basis transforms.
    #[must_use]
    pub const fn with_max_matrix_entries(mut self, limit: usize) -> Self {
        self.max_matrix_entries = limit;
        self
    }

    /// Caps the number of elementary row and column operations.
    #[must_use]
    pub const fn with_max_operations(mut self, limit: usize) -> Self {
        self.max_operations = limit;
        self
    }

    /// Caps the bit length of coefficients, including rational denominators.
    #[must_use]
    pub const fn with_max_coefficient_bits(mut self, limit: u64) -> Self {
        self.max_coefficient_bits = limit;
        self
    }

    /// Caps the degree of polynomial entries and elementary-operation multipliers.
    #[must_use]
    pub const fn with_max_polynomial_degree(mut self, limit: usize) -> Self {
        self.max_polynomial_degree = limit;
        self
    }

    /// Checks the entry count for a proposed dense matrix before allocating it.
    pub fn check_shape(self, rows: usize, cols: usize) -> Result<(), NormalFormError> {
        let entries = rows
            .checked_mul(cols)
            .ok_or(MatrixShapeError::SizeOverflow { rows, cols })?;
        if entries > self.max_matrix_entries {
            return Err(NormalFormError::MatrixEntries {
                limit: self.max_matrix_entries,
            });
        }
        Ok(())
    }

    pub(super) fn check_scalar(self, degree: usize, bits: u64) -> Result<(), NormalFormError> {
        if degree > self.max_polynomial_degree {
            return Err(NormalFormError::PolynomialDegree {
                limit: self.max_polynomial_degree,
            });
        }
        if bits > self.max_coefficient_bits {
            return Err(NormalFormError::CoefficientBits {
                limit: self.max_coefficient_bits,
            });
        }
        Ok(())
    }

    pub(super) fn charge(self, operations: &mut usize) -> Result<(), NormalFormError> {
        if *operations == self.max_operations {
            return Err(NormalFormError::Operations {
                limit: self.max_operations,
            });
        }
        *operations += 1;
        Ok(())
    }
}

impl Default for NormalFormLimits {
    fn default() -> Self {
        Self {
            max_matrix_entries: 1_000_000,
            max_operations: 1_000_000,
            max_coefficient_bits: 65_536,
            max_polynomial_degree: 1_024,
        }
    }
}

/// A matrix shape or deterministic resource bound prevented exact reduction.
#[derive(Clone, Copy, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum NormalFormError {
    #[error(transparent)]
    Shape(#[from] MatrixShapeError),
    #[error("normal-form matrix entry limit exceeded ({limit})")]
    MatrixEntries { limit: usize },
    #[error("normal-form elementary operation limit exceeded ({limit})")]
    Operations { limit: usize },
    #[error("normal-form coefficient bit limit exceeded ({limit})")]
    CoefficientBits { limit: u64 },
    #[error("normal-form polynomial degree limit exceeded ({limit})")]
    PolynomialDegree { limit: usize },
}
