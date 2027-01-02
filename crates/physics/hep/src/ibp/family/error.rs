//! Family construction and index-validation errors.

use symrs_algebra::linear::exact_field::FieldError;
use symrs_algebra::{RationalFunctionError, RationalFunctionMatrixError};
use thiserror::Error;

/// Errors from family construction and index validation.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum IntegralFamilyError {
    /// Family construction or routing was cancelled.
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    /// A propagator or momentum coefficient could not be represented.
    #[error(transparent)]
    Rational(#[from] RationalFunctionError),
    /// Exact routing or basis selection failed.
    #[error(transparent)]
    Basis(FieldError<RationalFunctionError>),
    /// Exact matrix construction or solution failed.
    #[error(transparent)]
    Matrix(RationalFunctionMatrixError),
    /// The external-product matrix is not square with the expected dimension.
    #[error("external-product matrix must be {expected}x{expected}")]
    ExternalProductShape { expected: usize },
    /// The external-product matrix is not symmetric.
    #[error("external-product matrix must be symmetric")]
    ExternalProductNotSymmetric,
    /// A propagator has the wrong number of loop coefficients.
    #[error("propagator has {found} loop coefficients, expected {expected}")]
    LoopCoefficientCount { expected: usize, found: usize },
    /// A propagator has the wrong number of external coefficients.
    #[error("propagator has {found} external coefficients, expected {expected}")]
    ExternalCoefficientCount { expected: usize, found: usize },
    /// The independent base lines do not match the scalar-product count.
    #[error("family has {found} base lines but needs {expected} independent lines")]
    BaseLineCount { expected: usize, found: usize },
    /// The base propagator matrix cannot be inverted.
    #[error("base propagator quadratic forms are linearly dependent")]
    SingularBase,
    /// A line index is out of range.
    #[error("line index {line} is out of range for {line_count} lines")]
    LineIndex { line: usize, line_count: usize },
    /// A scalar product refers to an unknown loop or external momentum.
    #[error("scalar product index is out of range")]
    ScalarProductIndex,
    /// The family has more lines than the 64-bit sector mask supports.
    #[error("families are limited to 64 denominator lines")]
    TooManyLines,
    /// A symmetry permutation has the wrong length.
    #[error("symmetry has {found} entries, expected {expected}")]
    SymmetryLength { expected: usize, found: usize },
    /// A sector map has unequal arities, repeated/ISP lines, or an empty or zero sector.
    #[error("a sector alias requires equally many distinct propagators on two nonzero sectors")]
    InvalidSectorAlias,
    /// A symmetry is not a permutation.
    #[error("symmetry map is not a permutation")]
    SymmetryNotAPermutation,
}

impl From<FieldError<RationalFunctionError>> for IntegralFamilyError {
    fn from(error: FieldError<RationalFunctionError>) -> Self {
        match error {
            FieldError::Cancelled(reason) => Self::Cancelled(reason),
            other => Self::Basis(other),
        }
    }
}

impl From<RationalFunctionMatrixError> for IntegralFamilyError {
    fn from(error: RationalFunctionMatrixError) -> Self {
        match error {
            RationalFunctionMatrixError::Cancelled(reason) => Self::Cancelled(reason),
            RationalFunctionMatrixError::Singular => Self::SingularBase,
            other => Self::Matrix(other),
        }
    }
}
