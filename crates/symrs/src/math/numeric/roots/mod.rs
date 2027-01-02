//! Bounded complex Newton root finding with explicit result epistemics.
//!
//! This first slice accepts univariate rational polynomials. Approximate results
//! carry the exact polynomial residual at the returned dyadic point; real roots
//! may instead be returned with an exact Sturm isolating certificate.

use num_rational::BigRational;
use symrs_algebra::{
    GaussianRational, GaussianRationalError, UniPolynomial,
    complex_exact::evaluate_exact_polynomial,
};
use thiserror::Error;

use crate::math::{
    BinaryPrecision, CertifiedRealAlgebraicError, HighPrecisionComplex, HighPrecisionError,
    NumericEvaluationError, RealAlgebraic, RealAlgebraicError,
};
use crate::{Polynomial, Symbol};

mod certification;
mod expression;
mod polynomial;
mod solver;

pub use solver::nsolve;

/// Maximum polynomial degree accepted by the numerical root finder.
pub const MAX_NUMERICAL_ROOT_DEGREE: usize = 16;
/// Maximum number of sparse terms accepted after exact polynomial conversion.
pub const MAX_NUMERICAL_ROOT_TERMS: usize = 512;
/// Maximum number of Newton updates attempted for one start point.
pub const MAX_NUMERICAL_ROOT_ITERATIONS: usize = 128;
/// Maximum unique expression nodes inspected before numerical evaluation.
pub const MAX_NUMERICAL_ROOT_EXPRESSION_NODES: usize = 4_096;
/// Maximum expression depth inspected before numerical evaluation.
pub const MAX_NUMERICAL_ROOT_EXPRESSION_DEPTH: usize = 256;
/// Extra binary bits used internally when the selected precision allows them.
pub const NUMERICAL_ROOT_GUARD_BITS: u32 = 32;

/// Reasons a bounded numerical root attempt cannot distinguish nearby roots.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum RootPrecisionEvidence {
    /// An exact discriminant/root-bound estimate cannot prove the requested
    /// output grid is finer than every pairwise complex-root separation.
    GlobalSeparationLowerBound {
        /// Lower bound on the squared distance between distinct complex roots.
        lower_bound_squared: BigRational,
    },
    /// More than one exact real root lies in the approximate root's matching
    /// neighborhood at the requested output precision.
    NearbyRealRoots {
        /// Number of distinct certified real roots in that neighborhood.
        count: usize,
    },
}

/// A finite bound that can stop numerical root finding or its exact preflight.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum NumericalRootResource {
    /// Distinct source expression nodes.
    ExpressionNodes,
    /// Source expression recursion depth.
    ExpressionDepth,
    /// Exact polynomial degree.
    PolynomialDegree,
    /// Exact polynomial sparse-term count.
    PolynomialTerms,
    /// Exact rational coefficient bit length.
    CoefficientBits,
}

/// Why Newton iteration failed to produce a sufficiently small residual.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum NumericalRootFailure {
    /// The derivative vanished at a point that was not an exact root.
    ZeroDerivative,
    /// Fixed-precision arithmetic could not change the iterate.
    Stagnation,
    /// The configured update count was exhausted.
    IterationLimit,
}

/// Typed refusals and bounded exact-analysis failures for the root finder.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum NumericalRootError {
    /// Exact evaluation of a candidate or its residual failed.
    #[error(transparent)]
    Gaussian(#[from] GaussianRationalError),
    /// The source is outside the supported univariate rational-polynomial
    /// fragment (for example it contains a function or a negative power).
    #[error("numerical root finding supports univariate rational polynomials only")]
    UnsupportedExpression,
    /// The expression or one of its domain conditions mentions another symbol.
    #[error("root expression contains unsupported symbol {name}")]
    OtherVariable {
        /// The unexpected symbol name.
        name: String,
    },
    /// The exact equation has infinitely many roots.
    #[error("the zero polynomial has every point as a root")]
    InfiniteRootSet,
    /// The exact polynomial has a repeated root; Newton iteration does not
    /// silently reinterpret it as a simple root.
    #[error("the input polynomial has a root of multiplicity {multiplicity}")]
    MultipleRootDetected {
        /// A repeated factor's exact multiplicity.
        multiplicity: u32,
    },
    /// The requested output precision cannot safely distinguish roots.
    #[error("{requested_bits}-bit output precision cannot distinguish nearby roots")]
    InsufficientPrecisionToDistinguishRoots {
        /// Requested fractional binary bits in the result.
        requested_bits: u32,
        /// Exact evidence for the conservative refusal.
        evidence: RootPrecisionEvidence,
    },
    /// The starting point is known to violate an expression domain condition.
    #[error("the starting point is undefined: {source}")]
    UndefinedStart {
        /// The exact numeric evaluator's domain failure.
        #[source]
        source: NumericEvaluationError,
    },
    /// Newton iteration stopped without establishing an exact or residual-small
    /// result.
    #[error("Newton iteration did not converge after {iterations} updates: {failure:?}")]
    NonConvergent {
        /// Number of updates attempted.
        iterations: usize,
        /// The stopping condition.
        failure: NumericalRootFailure,
    },
    /// A public, explicit input or analysis bound was reached.
    #[error("numerical root finding exceeded {resource:?} limit {limit}")]
    ResourceLimit {
        /// The bounded resource.
        resource: NumericalRootResource,
        /// The configured maximum.
        limit: usize,
    },
    /// High-precision fixed-point arithmetic failed.
    #[error(transparent)]
    HighPrecision(#[from] HighPrecisionError),
    /// The source could not be evaluated at the start for a non-domain reason.
    #[error(transparent)]
    NumericEvaluation(#[from] NumericEvaluationError),
    /// Caller cancellation or timeout.
    #[error(transparent)]
    Cancelled(#[from] crate::Cancelled),
    /// An interval evaluation failed during local certification.
    #[error(transparent)]
    Ball(#[from] symrs_algebra::ball::Error),
    /// Exact real-root isolation or comparison failed.
    #[error(transparent)]
    RealAlgebraic(#[from] RealAlgebraicError),
    /// Refining a proved real-root interval reached an exact-operation limit.
    #[error(transparent)]
    CertifiedRootRefinement(#[from] CertifiedRealAlgebraicError),
}

/// Exact residual components at an approximate root's represented dyadic point.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExactComplexResidual(GaussianRational);

impl ExactComplexResidual {
    /// Returns the exact real component of the polynomial residual.
    pub const fn real(&self) -> &BigRational {
        self.0.real_part()
    }

    /// Returns the exact imaginary component of the polynomial residual.
    pub const fn imaginary(&self) -> &BigRational {
        self.0.imaginary_part()
    }

    /// Returns whether exact substitution gave a zero residual.
    pub fn is_zero(&self) -> bool {
        self.0.is_zero()
    }

    /// Returns the exact squared complex magnitude of the residual.
    pub fn squared_magnitude(&self) -> BigRational {
        self.0.norm_squared()
    }
}

/// A residual-small high-precision point, without a root-existence certificate.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ApproximateRoot {
    value: HighPrecisionComplex,
    residual: ExactComplexResidual,
    iterations: usize,
    precision: BinaryPrecision,
}

impl ApproximateRoot {
    /// Returns the fixed-point complex value selected at the requested precision.
    pub const fn value(&self) -> &HighPrecisionComplex {
        &self.value
    }

    /// Returns the exact polynomial residual at the returned value.
    pub const fn residual(&self) -> &ExactComplexResidual {
        &self.residual
    }

    /// Returns the number of Newton updates used.
    pub const fn iterations(&self) -> usize {
        self.iterations
    }

    /// Returns the requested output precision.
    pub const fn precision(&self) -> BinaryPrecision {
        self.precision
    }
}

/// A rational complex root verified by exact substitution into the source
/// polynomial.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ProvedGaussianRationalRoot {
    polynomial: Polynomial,
    variable: Symbol,
    point: GaussianRational,
}

impl ProvedGaussianRationalRoot {
    /// Returns the exact source polynomial.
    pub const fn polynomial(&self) -> &Polynomial {
        &self.polynomial
    }

    /// Returns the exact real component of the root.
    pub const fn real(&self) -> &BigRational {
        self.point.real_part()
    }

    /// Returns the exact imaginary component of the root.
    pub const fn imaginary(&self) -> &BigRational {
        self.point.imaginary_part()
    }

    /// Rechecks the exact polynomial equation at this Gaussian-rational value.
    ///
    /// # Errors
    /// Returns an error on cancellation or invalid polynomial coefficients.
    pub fn verify(&self) -> Result<bool, GaussianRationalError> {
        let Ok(dense) = UniPolynomial::from_polynomial(
            &self.polynomial,
            &self.variable,
            MAX_NUMERICAL_ROOT_DEGREE,
        ) else {
            return Ok(false);
        };
        Ok(evaluate_exact_polynomial(dense.coefficients(), &self.point)?.is_zero())
    }
}

/// The epistemic status of one root-finding result.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum NumericalRootResult {
    /// A real root with an exact square-free polynomial and one-root Sturm interval.
    ProvedReal(RealAlgebraic),
    /// A Gaussian-rational complex root verified by exact substitution.
    ProvedGaussianRational(ProvedGaussianRationalRoot),
    /// A high-precision point with an exact residual, but no root-existence or
    /// root-isolation certificate.
    Approximate(ApproximateRoot),
}

#[cfg(test)]
mod tests {
    use num_bigint::BigInt;
    use num_rational::BigRational;
    use num_traits::{One, Zero};

    use crate::math::{BinaryPrecision, HighPrecisionComplex, HighPrecisionReal};
    use crate::{Expr, Symbol};

    use super::{
        NumericalRootError, NumericalRootFailure, NumericalRootResult, RootPrecisionEvidence,
        nsolve,
    };

    fn x() -> Expr {
        Expr::symbol("x")
    }

    fn q(numerator: i64, denominator: i64) -> BigRational {
        BigRational::new(BigInt::from(numerator), BigInt::from(denominator))
    }

    fn rational_expr(numerator: i64, denominator: i64) -> Expr {
        Expr::rational(numerator, denominator).expect("nonzero denominator")
    }

    fn precision(bits: u32) -> BinaryPrecision {
        BinaryPrecision::new(bits).expect("supported test precision")
    }

    fn complex(real: BigRational, imaginary: BigRational, bits: u32) -> HighPrecisionComplex {
        let p = precision(bits);
        HighPrecisionComplex::new(
            HighPrecisionReal::from_rational(&real, p).expect("real start"),
            HighPrecisionReal::from_rational(&imaginary, p).expect("imaginary start"),
        )
        .expect("equal component precision")
    }

    fn square(expression: Expr) -> Expr {
        Expr::pow(expression, 2).expect("nonnegative power")
    }

    #[test]
    fn irrational_real_root_returns_sturm_proof_instead_of_approximation() {
        let polynomial = Expr::add([square(x()), Expr::integer(-2)]);
        let start = complex(q(3, 2), BigRational::zero(), 128);
        let result = nsolve(&polynomial, &Symbol::new("x"), &start, precision(128)).unwrap();
        let NumericalRootResult::ProvedReal(root) = result else {
            panic!("an isolatable real root should be reported as proved");
        };
        root.verify_certificate().expect("Sturm certificate");
        let lower = root.isolating_interval().lower();
        let upper = root.isolating_interval().upper();
        assert!(lower > &BigRational::one());
        assert!(upper < &BigRational::from_integer(BigInt::from(2)));
        assert!(lower * lower < BigRational::from_integer(BigInt::from(2)));
        assert!(upper * upper > BigRational::from_integer(BigInt::from(2)));
    }

    #[test]
    fn rational_real_root_is_proved_after_newton_reaches_it_exactly() {
        let polynomial = Expr::add([x(), rational_expr(-3, 2)]);
        let start = complex(BigRational::one(), BigRational::zero(), 96);
        let result = nsolve(&polynomial, &Symbol::new("x"), &start, precision(96)).unwrap();
        let NumericalRootResult::ProvedReal(root) = result else {
            panic!("exact rational root should not be returned as approximate");
        };
        root.verify_certificate().expect("linear root certificate");
        assert!(root.isolating_interval().contains(&q(3, 2)));
    }

    #[test]
    fn exact_real_root_is_returned_when_newton_stagnates_below_output_resolution() {
        let leading = BigInt::one() << 100_usize;
        let polynomial = Expr::add([Expr::mul([Expr::integer(leading), x()]), Expr::integer(-1)]);
        let start = complex(BigRational::zero(), BigRational::zero(), 8);
        let result = nsolve(&polynomial, &Symbol::new("x"), &start, precision(8)).unwrap();
        let NumericalRootResult::ProvedReal(root) = result else {
            panic!("exact fallback should prove the nearby real root");
        };
        root.verify_certificate().expect("Sturm certificate");
        let exact_root = BigRational::new(BigInt::one(), BigInt::one() << 100_usize);
        assert!(root.isolating_interval().contains(&exact_root));
    }

    #[test]
    fn irrational_complex_root_returns_exact_point_residual_without_isolator() {
        let polynomial = Expr::add([square(x()), x(), Expr::integer(1)]);
        let start = complex(q(1, 5), q(4, 5), 128);
        let result = nsolve(&polynomial, &Symbol::new("x"), &start, precision(128)).unwrap();
        let NumericalRootResult::Approximate(root) = result else {
            panic!("non-rational complex roots have no certificate in this slice");
        };
        assert!(root.value().imaginary().is_positive());
        assert!(!root.residual().squared_magnitude().is_zero());
        let threshold = BigRational::new(BigInt::one(), BigInt::one() << 240_usize);
        assert!(root.residual().squared_magnitude() < threshold);
        assert_eq!(root.precision().bits(), 128);
        assert!(root.iterations() > 0);
    }

    #[test]
    fn exact_gaussian_rational_root_is_verified_by_substitution() {
        let polynomial = Expr::add([square(x()), Expr::integer(1)]);
        let start = complex(BigRational::zero(), BigRational::one(), 96);
        let result = nsolve(&polynomial, &Symbol::new("x"), &start, precision(96)).unwrap();
        let NumericalRootResult::ProvedGaussianRational(root) = result else {
            panic!("exact Gaussian-rational root should be proved");
        };
        assert!(root.verify().unwrap());
        let token = symrs_core::CancellationToken::new();
        token.cancel();
        assert!(matches!(
            symrs_core::with_cancellation(&token, || root.verify()),
            Err(symrs_algebra::GaussianRationalError::Cancelled(_))
        ));
        assert_eq!(root.real(), &BigRational::zero());
        assert_eq!(root.imaginary(), &BigRational::one());
    }

    #[test]
    fn zero_derivative_without_root_is_a_typed_nonconvergence() {
        let polynomial = Expr::add([square(x()), Expr::integer(1)]);
        let start = complex(BigRational::zero(), BigRational::zero(), 80);
        assert!(matches!(
            nsolve(&polynomial, &Symbol::new("x"), &start, precision(80)),
            Err(NumericalRootError::NonConvergent {
                failure: NumericalRootFailure::ZeroDerivative,
                ..
            })
        ));
    }

    #[test]
    fn close_distinct_roots_are_refused_at_insufficient_output_precision() {
        let close = Expr::add([x(), rational_expr(-1, 16)]);
        let nearby = Expr::add([x(), rational_expr(-65, 1024)]);
        let polynomial = Expr::mul([close, nearby]);
        let start = complex(q(1, 16), BigRational::zero(), 8);
        assert!(matches!(
            nsolve(&polynomial, &Symbol::new("x"), &start, precision(8)),
            Err(
                NumericalRootError::InsufficientPrecisionToDistinguishRoots {
                    requested_bits: 8,
                    evidence: RootPrecisionEvidence::GlobalSeparationLowerBound { .. },
                }
            )
        ));
    }

    #[test]
    fn repeated_root_is_reported_before_newton_can_split_it() {
        let factor = Expr::add([x(), Expr::integer(-1)]);
        let polynomial = square(factor);
        let start = complex(BigRational::one(), BigRational::zero(), 80);
        assert!(matches!(
            nsolve(&polynomial, &Symbol::new("x"), &start, precision(80)),
            Err(NumericalRootError::MultipleRootDetected { multiplicity: 2 })
        ));
    }

    #[test]
    fn a_start_at_a_rational_pole_is_a_typed_undefined_start() {
        let reciprocal = Expr::pow(x(), -1).expect("symbol reciprocal carries a nonzero guard");
        let start = complex(BigRational::zero(), BigRational::zero(), 80);
        assert!(matches!(
            nsolve(&reciprocal, &Symbol::new("x"), &start, precision(80)),
            Err(NumericalRootError::UndefinedStart { .. })
        ));
    }

    #[test]
    fn unrelated_cluster_does_not_veto_a_locally_isolated_root() {
        let cluster = Expr::mul([x(), x() - rational_expr(1, 1 << 20)]);
        let polynomial = Expr::mul([cluster, square(x()) - 2]);
        let start = complex(q(3, 2), BigRational::zero(), 16);
        let NumericalRootResult::ProvedReal(root) =
            nsolve(&polynomial, &Symbol::new("x"), &start, precision(16)).unwrap()
        else {
            panic!("a distant cluster must not veto the local certificate");
        };
        root.verify_certificate().unwrap();
        let interval = root.isolating_interval();
        assert!(interval.lower() > &BigRational::one());
        assert!(interval.upper() - interval.lower() <= q(1, 1 << 16));
    }

    #[test]
    fn complex_candidate_does_not_require_separating_an_unrelated_cluster() {
        let polynomial = Expr::mul([x(), x() - rational_expr(1, 1 << 20), square(x()) + 1]);
        let start = complex(BigRational::zero(), BigRational::one(), 16);
        let NumericalRootResult::ProvedGaussianRational(root) =
            nsolve(&polynomial, &Symbol::new("x"), &start, precision(16)).unwrap()
        else {
            panic!("the exact root i is isolated");
        };
        assert!(root.verify().unwrap());
    }

    #[test]
    fn rejected_degree_is_not_evaluated_at_the_start() {
        let polynomial = Expr::pow(x(), 2_000_000).unwrap();
        let start = complex(q(2, 1), BigRational::zero(), 80);
        assert!(matches!(
            nsolve(&polynomial, &Symbol::new("x"), &start, precision(80)),
            Err(NumericalRootError::ResourceLimit {
                resource: super::NumericalRootResource::PolynomialDegree,
                ..
            })
        ));
    }

    #[test]
    fn square_free_layers_detect_repeated_complex_roots() {
        let polynomial = Expr::pow(square(x()) + 1, 3).unwrap();
        let start = complex(BigRational::zero(), BigRational::one(), 80);
        assert!(matches!(
            nsolve(&polynomial, &Symbol::new("x"), &start, precision(80)),
            Err(NumericalRootError::MultipleRootDetected { multiplicity: 3 })
        ));
    }

    #[test]
    fn cancellation_interrupts_root_preparation() {
        let polynomial = square(x()) - 2;
        let start = complex(BigRational::one(), BigRational::zero(), 80);
        let token = symrs_core::CancellationToken::new();
        token.cancel();
        let result = symrs_core::with_cancellation(&token, || {
            nsolve(&polynomial, &Symbol::new("x"), &start, precision(80))
        });
        assert!(matches!(result, Err(NumericalRootError::Cancelled(_))));
    }

    #[test]
    fn exact_start_in_a_nonlinear_polynomial_retains_rational_identity() {
        let polynomial = square(x()) - 1;
        let start = complex(BigRational::one(), BigRational::zero(), 80);
        let NumericalRootResult::ProvedReal(root) =
            nsolve(&polynomial, &Symbol::new("x"), &start, precision(80)).unwrap()
        else {
            panic!("expected a proved rational root");
        };
        assert_eq!(root.exact_rational(), Some(BigRational::one()));
    }

    #[test]
    fn sturm_fallback_counts_both_closed_neighborhood_endpoints() {
        let polynomial = square(x()) - rational_expr(1, 256);
        let start = complex(BigRational::zero(), BigRational::zero(), 8);
        assert!(matches!(
            nsolve(&polynomial, &Symbol::new("x"), &start, precision(8)),
            Err(
                NumericalRootError::InsufficientPrecisionToDistinguishRoots {
                    evidence: RootPrecisionEvidence::NearbyRealRoots { count: 2 },
                    ..
                }
            )
        ));
    }
}
