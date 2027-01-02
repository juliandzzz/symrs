#![allow(clippy::mutable_key_type)]

//! Exact polynomial and rational-function algebra kernel for CAS.

// Dense transforms can turn a few sparse exponents into multi-gigabyte
// allocations. Check storage before touching pages, even with unlimited work.
const MAX_DENSE_WORKSPACE_BYTES: usize = 512 << 20;

pub use symrs_core::{
    DomainCondition, Expr, ExprError, ExprView, FunctionSymbol, Symbol, free_symbols,
};

pub mod ball;
// Certification consumes factorization; the base polynomial ring does not.
#[path = "polynomial/certified.rs"]
pub mod certified;
#[path = "polynomial/compact/mod.rs"]
mod compact;
pub mod curves;
pub mod extension;
// Parametric reduction uses series arithmetic, which already depends on number fields.
#[path = "extension/reduction.rs"]
mod extension_reduction;
pub mod factorization;
pub mod fields;
// Prime-field splitting consumes PLUQ, while rational factorization feeds
// Frobenius normal forms. Keep those dependency layers independent.
#[path = "factorization/finite_field.rs"]
mod finite_field_factorization;
pub mod ideal;
#[path = "polynomial/karatsuba.rs"]
mod karatsuba;
// Rational factorization uses LLL and feeds linear normal forms.
#[path = "linear/lattice/mod.rs"]
pub mod lattice;
pub mod linear;
pub mod modular;
pub mod parametric;
pub mod polynomial;
pub mod prelude {
    //! Common imports for exact polynomial and rational-function algebra.

    pub use crate::ball::{ComplexBall, RealBall, RealBallSpecialFunctions};
    pub use crate::{
        CoefficientDomain, CompactPoly, Polynomial, PolynomialError, PrimePool, RationalFunction,
        UniPolynomial, Zp64,
    };
}
pub mod rational;
pub use series::scaling;
pub mod series;

pub mod high_precision;
pub mod ntheory;

pub use compact::{
    CompactGcdImage, CompactGcdLifter, CompactGcdPlan, CompactGcdSession, GcdLimits,
};
pub use extension::{
    AlgExtElem, AlgebraicExtension, AlgebraicLift, AlgebraicRoot, ComplexAlgebraicRoot,
    ExtFactorization, ExtPoly, ExtensionError, Qqbar, TowerContext, TowerLimits, TowerNumber,
    factor_expr_over_extension, factor_over_extension, merge_extensions,
};
pub use factorization::multivariate_factorization;
pub use fields::generic_ring::{AlgebraError, AlgebraResult, TruthValue};
pub use fields::{algebraic_number_field, coefficient_domain, complex_exact, generic_ring};
pub use ideal::{commutative, groebner, ideals, noncommutative};
pub use linear::{
    ModularSolveLimits, matrix, solve_sparse_rational_modular,
    solve_sparse_rational_modular_with_limits, sparse_matrix, sparse_zp64,
};
pub use modular::multivariate_reconstruct::{
    BlackBoxReconstructLimits, PrimeProbeBatch, RationalReconstructState,
    reconstruct_rational_black_box, reconstruct_rational_with_batches,
};
pub use modular::{
    BlackBoxEvalError, ModularBlackBox, PrimePool, Zp64, crt_bigint, large_primes,
    reconstruct_modular, reconstruct_rational, reconstruct_univariate_rational_zp64,
};
pub use modular::{
    finite_field, modular_arithmetic, modular_coprime, multivariate_reconstruct, number_theory,
    structured_coprime,
};
pub use parametric::{
    elimination, parametric_polynomial, polynomial_utilities, rational_decomposition, square_free,
    subresultant,
};
pub use rational::{rational_function, univariate};

pub use algebraic_number_field::{
    AlgebraicInverseCertificate, AlgebraicNumber, AlgebraicNumberError, AlgebraicNumberField,
    MAX_ALGEBRAIC_ELEMENT_INPUT_DEGREE, MAX_ALGEBRAIC_FIELD_COEFFICIENT_BITS,
    MAX_ALGEBRAIC_FIELD_DEGREE, MAX_IRREDUCIBILITY_CERTIFICATE_PRIME,
};
pub use coefficient_domain::{
    CoefficientDomain, RationalField, RationalFieldError, RationalFunctionField,
};
pub use complex_exact::{
    ComplexSemantic, ComplexSemanticError, GaussianRational, GaussianRationalError,
};
pub use elimination::{
    EliminationError, EliminationLimits, EliminationResource, discriminant,
    discriminant_with_limits, resultant, resultant_with_limits,
};
pub use factorization::{
    FactorizationError, FactorizationLimits, FactorizationOutcome, FactorizationResource,
    FactorizationResourceLimit, FactorizationUnsupported, PolynomialFactor,
    PolynomialFactorization, factor_univariate_polynomial,
    factor_univariate_polynomial_with_limits,
};
pub use finite_field::{
    FiniteFieldError, FiniteFieldPolynomial, MAX_FINITE_FIELD_CHARACTERISTIC,
    MAX_FINITE_FIELD_DEGREE, MAX_SQUAREFREE_FACTOR_CHARACTERISTIC, MAX_SQUAREFREE_FACTOR_DEGREE,
    PrimeField,
};
pub use groebner::{
    GroebnerBasis, GroebnerBasisError, GroebnerLimits, GroebnerResource, GroebnerStats,
    MonomialOrder,
};
pub use high_precision::{
    BinaryPrecision, HighPrecisionComplex, HighPrecisionError, HighPrecisionReal,
    MAX_BINARY_PRECISION_BITS, MAX_NUMERIC_MAGNITUDE_BITS, MAX_NUMERIC_POWER_EXPONENT,
    MAX_NUMERIC_RATIONAL_BITS, MAX_NUMERIC_SERIES_ITERATIONS, MAX_NUMERIC_TRIG_ARGUMENT,
    MIN_BINARY_PRECISION_BITS,
};
pub use ideals::{
    ModuleIdealError, ModuleIdealLimits, ModuleIdealResource, PolynomialIdeal,
    univariate_syzygy_generators, univariate_syzygy_generators_with_limits,
};
pub use matrix::{RationalFunctionMatrix, RationalFunctionMatrixError};
pub use modular_arithmetic::{
    CrtSolution, MAX_CRT_COMBINED_MODULUS_BITS, MAX_MODULAR_EXPONENT_BITS,
    MAX_MODULAR_MODULUS_BITS, MAX_MODULAR_OPERAND_BITS, ModularArithmeticError,
    ModularArithmeticResource, chinese_remainder_pair, modular_inverse, modular_pow,
    modular_remainder, symmetric_residue,
};
pub use number_theory::{integer_gcd, integer_lcm, is_prime_u64};
pub use parametric_polynomial::{
    ParametricFactor, ParametricFactorization, ParametricFactorizationOutcome,
    ParametricFactorizationUnsupported, ParametricPolynomial, ParametricPolynomialError,
    ParametricSquareFreeFactor, ParametricSquareFreeFactorization,
};
pub use polynomial::{
    CompactPoly, Monomial, PackedMonomial, Polynomial, PolynomialError, PolynomialTerms, SmallInt,
};
pub use polynomial_utilities::{
    PolynomialDivision, PolynomialUtilityError, PolynomialUtilityOutcome,
    PolynomialUtilityUnsupported, coefficient_in_variable, coefficient_of_form,
    leading_coefficient_in_variable, polynomial_in_all_variables, polynomial_in_variable,
    polynomial_q, polynomial_q_in, polynomial_q_in_degree_at_most, polynomial_quotient,
    polynomial_quotient_remainder, polynomial_remainder,
};
pub use rational_decomposition::{
    MAX_PARTIAL_FRACTION_DEGREE, ParametricPartialFractionDecomposition,
    ParametricPartialFractionTerm, ParametricRationalDecompositionError,
    PartialFractionDecomposition, PartialFractionTerm, RationalDecompositionError,
    expressions_equivalent_as_rational_functions, partial_fraction_decomposition,
    partial_fraction_decomposition_parametric, rational_function_matches_expr,
};
pub use rational_function::{RationalFunction, RationalFunctionError};
pub use sparse_matrix::{
    SparseEliminationStatistics, SparseMatrixError, SparseMatrixLimits, SparseMatrixResource,
    SparseRationalFunctionMatrix,
};
pub use sparse_zp64::SparseMatrixZp64;
pub use square_free::{
    ParametricSquareFreeFactorTerm, SquareFreeError, SquareFreeFactor, SquareFreeFactorization,
    parametric_square_free_factorization, square_free_factorization,
};
pub use subresultant::{
    ParametricSubresultantTerm, SubresultantError, SubresultantTerm, parametric_subresultant_gcd,
    parametric_subresultant_sequence, subresultant_gcd, subresultant_sequence,
};
pub use univariate::{PolynomialConversionError, UniPolynomial, VariableMismatch};
