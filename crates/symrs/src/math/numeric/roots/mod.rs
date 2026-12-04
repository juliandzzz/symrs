//! Bounded complex Newton root finding with explicit result epistemics.
//!
//! This first slice accepts univariate rational polynomials. Approximate results
//! carry the exact polynomial residual at the returned dyadic point; real roots
//! may instead be returned with an exact Sturm isolating certificate.

use num_rational::BigRational;
use num_traits::Zero;
use thiserror::Error;

use self::polynomial::dense_coefficients;
use crate::math::{
    BinaryPrecision, CertifiedRealAlgebraicError, EliminationError, FactorizationError,
    HighPrecisionComplex, HighPrecisionError, NumericEvaluationError, RealAlgebraic,
    RealAlgebraicError,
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
    /// Exact polynomial factorization work.
    Factorization,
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
    /// Exact factorization failed an internal invariant.
    #[error(transparent)]
    Factorization(#[from] FactorizationError),
    /// Exact real-root isolation or comparison failed.
    #[error(transparent)]
    RealAlgebraic(#[from] RealAlgebraicError),
    /// Refining a proved real-root interval reached an exact-operation limit.
    #[error(transparent)]
    CertifiedRootRefinement(#[from] CertifiedRealAlgebraicError),
    /// Exact discriminant computation failed an arithmetic/resource check.
    #[error(transparent)]
    Elimination(#[from] EliminationError),
}

/// Exact residual components at an approximate root's represented dyadic point.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExactComplexResidual {
    real: BigRational,
    imaginary: BigRational,
}

impl ExactComplexResidual {
    /// Returns the exact real component of the polynomial residual.
    pub const fn real(&self) -> &BigRational {
        &self.real
    }

    /// Returns the exact imaginary component of the polynomial residual.
    pub const fn imaginary(&self) -> &BigRational {
        &self.imaginary
    }

    /// Returns the exact squared complex magnitude of the residual.
    pub fn squared_magnitude(&self) -> BigRational {
        &self.real * &self.real + &self.imaginary * &self.imaginary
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
    real: BigRational,
    imaginary: BigRational,
}

impl ProvedGaussianRationalRoot {
    /// Returns the exact source polynomial.
    pub const fn polynomial(&self) -> &Polynomial {
        &self.polynomial
    }

    /// Returns the exact real component of the root.
    pub const fn real(&self) -> &BigRational {
        &self.real
    }

    /// Returns the exact imaginary component of the root.
    pub const fn imaginary(&self) -> &BigRational {
        &self.imaginary
    }

    /// Rechecks the exact polynomial equation at this Gaussian-rational value.
    pub fn verify(&self) -> bool {
        let Some(coefficients) = dense_coefficients(&self.polynomial, &self.variable) else {
            return false;
        };
        evaluate_exact_polynomial(
            &coefficients,
            &ExactComplex {
                real: self.real.clone(),
                imaginary: self.imaginary.clone(),
            },
        )
        .is_zero()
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

#[derive(Clone, Debug)]
struct ExactComplex {
    real: BigRational,
    imaginary: BigRational,
}

impl ExactComplex {
    fn zero() -> Self {
        Self {
            real: BigRational::zero(),
            imaginary: BigRational::zero(),
        }
    }

    fn is_zero(&self) -> bool {
        self.real.is_zero() && self.imaginary.is_zero()
    }

    fn add(&self, other: &Self) -> Self {
        Self {
            real: &self.real + &other.real,
            imaginary: &self.imaginary + &other.imaginary,
        }
    }

    fn multiply(&self, other: &Self) -> Self {
        Self {
            real: &self.real * &other.real - &self.imaginary * &other.imaginary,
            imaginary: &self.real * &other.imaginary + &self.imaginary * &other.real,
        }
    }
}

fn evaluate_exact_polynomial(coefficients: &[BigRational], point: &ExactComplex) -> ExactComplex {
    let Some(leading) = coefficients.last() else {
        return ExactComplex::zero();
    };
    let mut result = ExactComplex {
        real: leading.clone(),
        imaginary: BigRational::zero(),
    };
    for coefficient in coefficients[..coefficients.len() - 1].iter().rev() {
        result = result.multiply(point).add(&ExactComplex {
            real: coefficient.clone(),
            imaginary: BigRational::zero(),
        });
    }
    result
}

#[cfg(test)]
mod tests;
