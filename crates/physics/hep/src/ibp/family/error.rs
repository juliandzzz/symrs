//! Family construction and index-validation errors.

use thiserror::Error;

/// Errors from family construction and index validation.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum IntegralFamilyError {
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
    /// A symmetry is not a permutation.
    #[error("symmetry map is not a permutation")]
    SymmetryNotAPermutation,
}
