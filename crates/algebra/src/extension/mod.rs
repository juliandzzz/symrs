//! Exact simple number fields, algebraic roots, and factorization over them.

mod complex_root;
mod embedding;
mod expression;
mod factor;
mod field;
mod norm;
mod polynomial;
mod primitive;
mod rational;
mod root;

pub use complex_root::ComplexAlgebraicRoot;
pub use expression::factor_expr_with_extensions;
pub use factor::{ExtFactorization, factor_over_extension};
pub use field::{AlgExtElem, AlgebraicExtension};
pub use polynomial::ExtPoly;
pub use primitive::merge_extensions;
pub use root::AlgebraicRoot;

use thiserror::Error;

/// An invalid input or an exact computation that could not be certified.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum ExtensionError {
    #[error("a minimal polynomial must have positive degree")]
    InvalidMinimalPolynomial,
    #[error("the supplied minimal polynomial is reducible over Q")]
    ReducibleMinimalPolynomial,
    #[error("operands belong to different algebraic extensions")]
    FieldMismatch,
    #[error("division by zero")]
    DivisionByZero,
    #[error("polynomial division is not exact")]
    InexactDivision,
    #[error("zero does not have a finite factorization")]
    ZeroPolynomial,
    #[error("expression is not a polynomial over the supplied extension")]
    NotPolynomial,
    #[error("a deterministic factorization resource bound was exceeded")]
    ResourceLimit,
    #[error("exact algebraic reconstruction failed")]
    CertificationFailed,
    #[error("root index {index} is outside the {root_count} indexed roots")]
    RootIndexOutOfBounds { index: usize, root_count: usize },
    #[error("the generator expressions do not identify compatible embeddings")]
    AmbiguousEmbedding,
}

#[cfg(test)]
mod tests;
