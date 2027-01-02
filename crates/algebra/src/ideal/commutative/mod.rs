//! Exact computations over Q and rational function fields.

mod algebraic;
mod error;
mod field_saturation;
mod hilbert;
mod localization;
mod operations;
mod primary;
mod ring;
mod syzygy;

/// A primary ideal and its associated prime, both over the original coefficient field.
pub type PrimaryComponent<I = super::ideals::PolynomialIdeal> = primary::PrimaryComponent<I>;
pub use algebraic::{
    AlgebraicCoefficients, RealCoefficients, eliminate_exprs_with_limits,
    groebner_basis_exprs_with_limits, normal_form_expr_with_limits, resultant_exprs,
};
pub use error::CommutativeAlgebraError;
pub use hilbert::{
    HilbertLimits, HilbertPolynomial, HilbertSeries, affine_hilbert_polynomial, hilbert_polynomial,
    hilbert_series, hilbert_series_with_limits, krull_dimension, krull_dimension_with_limits,
};
pub use operations::{
    RadicalLimits, eliminate_variables, eliminate_variables_with_limits, ideal_quotient,
    ideal_quotient_with_limits, ideal_saturation, ideal_saturation_ideal,
    ideal_saturation_ideal_with_limits, ideal_saturation_with_limits, radical_contains,
    radical_contains_with_limits, zero_dimensional_radical, zero_dimensional_radical_with_limits,
};
pub use primary::{
    PrimaryDecompositionLimits, primary_decomposition, primary_decomposition_with_limits,
    zero_dimensional_primary_decomposition, zero_dimensional_primary_decomposition_with_limits,
};
pub use syzygy::{
    GradedBettiTable, ResolutionDifferential, SchreyerResolution, SyzygyLimits, graded_betti_table,
    graded_betti_table_with_limits, multivariate_syzygy_generators,
    multivariate_syzygy_generators_with_limits, parametric_graded_betti_table,
    parametric_graded_betti_table_with_limits, parametric_schreyer_resolution,
    parametric_schreyer_resolution_with_limits, parametric_syzygy_generators,
    parametric_syzygy_generators_with_limits, schreyer_resolution, schreyer_resolution_with_limits,
};

#[cfg(test)]
mod tests;
