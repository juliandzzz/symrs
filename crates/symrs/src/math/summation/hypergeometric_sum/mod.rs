//! Exact finite sums for rational functions times rational geometric powers.

mod certificate;
mod direct;
mod evaluation;
mod telescoping;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use thiserror::Error;

use crate::math::gosper::{GosperError, GosperLimits, gosper_antidifference_with_limits};
use crate::math::matrix::RationalFunctionMatrixError;
use crate::math::rational_function::{RationalFunction, RationalFunctionError};
use crate::{Polynomial, PolynomialError, SumError, Symbol};

pub use certificate::FiniteDifferenceCertificate;

use self::direct::direct_sum;
use self::evaluation::validate_rational_part;
use self::telescoping::{hypergeometric_shift_quotient, polynomial_antidifference, try_telescope};

/// Resource limits for exact finite hypergeometric sums.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FiniteSumLimits {
    /// Limits passed to the exact rational-shift Gosper core.
    pub gosper: GosperLimits,
    /// Maximum number of terms in an exact enumeration fallback.
    pub max_direct_terms: usize,
    /// Maximum exact numerator or denominator bit length in a returned value.
    pub max_coefficient_bits: u64,
    /// Maximum estimated bit length for a geometric power.
    pub max_power_bits: u64,
    /// Maximum interval span scanned pointwise while certifying regularity.
    pub max_domain_scan: usize,
}

impl Default for FiniteSumLimits {
    fn default() -> Self {
        Self {
            gosper: GosperLimits::default(),
            max_direct_terms: 100_000,
            max_coefficient_bits: 16_384,
            max_power_bits: 65_536,
            max_domain_scan: 10_000,
        }
    }
}

/// A finite summation resource that bounded the exact computation.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum FiniteSumResource {
    /// Exact direct summation would require too many terms.
    #[error("direct sum has {terms} terms, exceeding limit {maximum}")]
    DirectTerms { terms: BigInt, maximum: usize },
    /// A geometric power would exceed its output-size limit.
    #[error("geometric power needs about {bits} bits, exceeding limit {maximum}")]
    PowerBits { bits: BigInt, maximum: u64 },
    /// A rational coefficient or evaluated result exceeded its size limit.
    #[error("exact coefficient needs {bits} bits, exceeding limit {maximum}")]
    CoefficientBits { bits: u64, maximum: u64 },
    /// The exact interval-domain check could not prove regularity within limits.
    #[error("could not certify interval regularity over {lower}..={upper}")]
    DomainValidation { lower: BigInt, upper: BigInt },
}

/// Errors from exact finite summation of rational-geometric terms.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum FiniteSumError {
    /// A geometric ratio must be nonzero because negative powers are supported.
    #[error("the rational geometric ratio must be nonzero")]
    ZeroGeometricRatio,
    /// The rational part depends on an unsupported variable.
    #[error("rational part also depends on unsupported variable {0}")]
    OtherVariable(String),
    /// The summand is undefined at a concrete integer in the actual sum range.
    #[error("rational part has a pole at summation index {index}")]
    PoleAt { index: BigInt },
    /// A configured exact-computation limit was reached.
    #[error("finite summation resource limit: {0}")]
    ResourceLimit(#[from] FiniteSumResource),
    /// Gosper exact arithmetic failed for a reason other than absence or a limit.
    #[error(transparent)]
    Gosper(#[from] GosperError),
    /// Exact rational-function operation failed.
    #[error(transparent)]
    RationalFunction(#[from] RationalFunctionError),
    /// Existing polynomial operations failed.
    #[error(transparent)]
    Polynomial(#[from] PolynomialError),
    /// Existing Faulhaber power-sum construction failed.
    #[error(transparent)]
    PowerSum(#[from] SumError),
    /// Existing rational-function matrix operation failed.
    #[error(transparent)]
    Matrix(#[from] RationalFunctionMatrixError),
    /// The proposed antidifference failed an independent exact check.
    #[error("internal finite-difference certificate construction failed")]
    InvalidCertificate,
}

/// The algorithm used to produce a finite sum.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FiniteSumMethod {
    /// A polynomial antidifference was formed from the existing Faulhaber sums.
    PowerSumPolynomial,
    /// A polynomial-geometric antidifference was solved by exact matrix algebra.
    PolynomialGeometric,
    /// A rational Gosper certificate supplied the antidifference.
    Gosper,
    /// The exact finite range was evaluated term by term.
    DirectEnumeration,
    /// Karr's adjacent reversed bounds denote the empty sum.
    Empty,
    /// The rational part is identically zero.
    ZeroTerm,
}

/// A finite exact summation result, with a certificate when telescoped.
#[derive(Clone, Debug)]
pub struct FiniteSumResult {
    value: BigRational,
    method: FiniteSumMethod,
    certificate: Option<FiniteDifferenceCertificate>,
}

impl FiniteSumResult {
    /// Returns the exact rational sum.
    pub fn value(&self) -> &BigRational {
        &self.value
    }

    /// Returns the algorithm used for this result.
    pub fn method(&self) -> FiniteSumMethod {
        self.method
    }

    /// Returns the pointwise-valid exact difference certificate, if telescoped.
    pub fn certificate(&self) -> Option<&FiniteDifferenceCertificate> {
        self.certificate.as_ref()
    }
}

/// Sums A(k) q^k for concrete integer bounds, with Karr reversed-bound semantics.
///
/// The supported rational-hypergeometric representation is explicitly
/// A(k)q^k, where A is a univariate member of Q(k) and q is a nonzero rational.
/// This includes every polynomial-geometric term P(k)q^k without a factorial or
/// binomial expression engine. Gosper telescoping is used when an exact rational
/// antidifference is available; otherwise the concrete finite interval is
/// evaluated directly, subject to the enumeration and arithmetic limits.
///
/// For lower > upper, the convention is
/// sum(k=lower..upper) f(k) = -sum(k=upper+1..lower-1) f(k).
///
/// # Errors
/// Returns a typed pole, unsupported-variable, arithmetic, or resource-limit
/// error. A Gosper resource limit may still be followed by successful bounded
/// direct enumeration.
pub fn finite_rational_geometric_sum(
    rational_part: &RationalFunction,
    variable: &Symbol,
    geometric_ratio: &BigRational,
    lower: &BigInt,
    upper: &BigInt,
) -> Result<FiniteSumResult, FiniteSumError> {
    finite_rational_geometric_sum_with_limits(
        rational_part,
        variable,
        geometric_ratio,
        lower,
        upper,
        &FiniteSumLimits::default(),
    )
}

/// Limit-configurable form of finite_rational_geometric_sum.
pub fn finite_rational_geometric_sum_with_limits(
    rational_part: &RationalFunction,
    variable: &Symbol,
    geometric_ratio: &BigRational,
    lower: &BigInt,
    upper: &BigInt,
    limits: &FiniteSumLimits,
) -> Result<FiniteSumResult, FiniteSumError> {
    if geometric_ratio.is_zero() {
        return Err(FiniteSumError::ZeroGeometricRatio);
    }
    validate_rational_part(rational_part, variable)?;
    if rational_part.is_zero() {
        return Ok(FiniteSumResult {
            value: BigRational::zero(),
            method: FiniteSumMethod::ZeroTerm,
            certificate: None,
        });
    }
    if lower == &(upper + BigInt::one()) {
        return Ok(FiniteSumResult {
            value: BigRational::zero(),
            method: FiniteSumMethod::Empty,
            certificate: None,
        });
    }
    let request = SumRequest {
        rational_part,
        geometric_ratio,
        variable,
        lower,
        upper,
        limits,
    };

    if let Some(polynomial) = rational_part.to_polynomial().ok()
        && let Some((coefficient, method)) =
            polynomial_antidifference(&polynomial, variable, geometric_ratio, limits)?
        && let Some(result) = try_telescope(&request, &coefficient, method)?
    {
        return Ok(result);
    }

    let ratio = hypergeometric_shift_quotient(rational_part, variable, geometric_ratio)?;
    match gosper_antidifference_with_limits(&ratio, variable, &limits.gosper) {
        Ok(certificate) => {
            let coefficient = certificate.multiplier().mul(rational_part)?;
            if let Some(result) = try_telescope(&request, &coefficient, FiniteSumMethod::Gosper)? {
                return Ok(result);
            }
            direct_sum(
                rational_part,
                variable,
                geometric_ratio,
                lower,
                upper,
                limits,
            )
        }
        Err(GosperError::NoRationalAntidifference { .. } | GosperError::ResourceLimit(_)) => {
            direct_sum(
                rational_part,
                variable,
                geometric_ratio,
                lower,
                upper,
                limits,
            )
        }
        Err(error) => Err(error.into()),
    }
}

/// Sums a polynomial P(k) times a nonzero rational geometric power q^k.
pub fn finite_polynomial_geometric_sum(
    polynomial: &Polynomial,
    variable: &Symbol,
    geometric_ratio: &BigRational,
    lower: &BigInt,
    upper: &BigInt,
) -> Result<FiniteSumResult, FiniteSumError> {
    finite_rational_geometric_sum(
        &RationalFunction::from_polynomial(polynomial.clone()),
        variable,
        geometric_ratio,
        lower,
        upper,
    )
}

#[derive(Clone, Copy)]
struct SumRequest<'a> {
    rational_part: &'a RationalFunction,
    geometric_ratio: &'a BigRational,
    variable: &'a Symbol,
    lower: &'a BigInt,
    upper: &'a BigInt,
    limits: &'a FiniteSumLimits,
}

#[cfg(test)]
mod tests;
