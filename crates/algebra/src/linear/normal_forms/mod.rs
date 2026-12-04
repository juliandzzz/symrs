//! Exact integer and polynomial normal forms (HNF, SNF, Frobenius) and PID module decomposition.
//!
//! Exact forms return unimodular or similarity transforms over the input ring.
//! The separate [`numeric_decompositions`] module provides symbolic 2×2 formulas
//! and floating-point decompositions with measured tolerance checks.

mod frobenius;
mod integer;
mod limits;
mod matrix;
pub mod numeric_decompositions;
mod pid_module;
mod polynomial;
mod reduction;

pub use frobenius::{
    FrobeniusError, RationalCanonicalForm, rational_canonical_form,
    rational_canonical_form_with_limits,
};
pub use integer::{
    integer_column_hermite_form, integer_column_hermite_form_with_limits, integer_row_hermite_form,
    integer_row_hermite_form_with_limits, integer_smith_form, integer_smith_form_with_limits,
};
pub use limits::{NormalFormError, NormalFormLimits};
pub use matrix::{DenseMatrix, MatrixShapeError};
pub use pid_module::{
    FiniteAbelianGroupClassification, FiniteAbelianGroupError, PidModuleDecomposition,
    PrimaryCyclicDecomposition, classify_finite_abelian_group,
    classify_finite_abelian_group_with_limits, decompose_integer_module,
    decompose_integer_module_with_limits, decompose_polynomial_module,
    decompose_polynomial_module_with_limits,
};
pub use polynomial::{
    polynomial_hermite_form, polynomial_hermite_form_with_limits, polynomial_smith_form,
    polynomial_smith_form_with_limits,
};
pub use reduction::{HermiteForm, SmithForm};

#[cfg(test)]
mod tests;
