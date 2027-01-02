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
use crate::summation::SumError;
use crate::{Polynomial, PolynomialError, Symbol};

pub use certificate::FiniteDifferenceCertificate;

use self::direct::direct_sum;
use self::evaluation::validate_rational_part;
pub(super) use self::telescoping::hypergeometric_shift_quotient;
use self::telescoping::{polynomial_antidifference, try_telescope};

/// Resource limits for exact finite hypergeometric sums.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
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

impl FiniteSumLimits {
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            gosper: GosperLimits::unbounded(),
            max_direct_terms: usize::MAX,
            max_coefficient_bits: u64::MAX,
            max_power_bits: u64::MAX,
            max_domain_scan: usize::MAX,
        }
    }

    #[must_use]
    pub const fn with_gosper(mut self, value: GosperLimits) -> Self {
        self.gosper = value;
        self
    }

    #[must_use]
    pub const fn with_max_direct_terms(mut self, value: usize) -> Self {
        self.max_direct_terms = value;
        self
    }

    #[must_use]
    pub const fn with_max_coefficient_bits(mut self, value: u64) -> Self {
        self.max_coefficient_bits = value;
        self
    }

    #[must_use]
    pub const fn with_max_power_bits(mut self, value: u64) -> Self {
        self.max_power_bits = value;
        self
    }

    #[must_use]
    pub const fn with_max_domain_scan(mut self, value: usize) -> Self {
        self.max_domain_scan = value;
        self
    }
}

impl Default for FiniteSumLimits {
    fn default() -> Self {
        Self::unbounded()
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
mod tests {
    use num_bigint::BigInt;
    use num_rational::BigRational;
    use num_traits::{One, Zero};

    use crate::math::gosper::shift_rational_function;

    use super::evaluation::rational_power;

    use super::*;
    use crate::{Expr, RationalFunction};

    fn symbol() -> (Symbol, RationalFunction) {
        let variable = Symbol::new("k");
        (variable.clone(), RationalFunction::variable(variable))
    }

    fn polynomial(expression: Expr) -> Polynomial {
        Polynomial::from_expr(&expression).expect("polynomial expression")
    }

    fn ratio(value: i64) -> BigRational {
        BigRational::from_integer(BigInt::from(value))
    }

    fn sum(
        rational: &RationalFunction,
        variable: &Symbol,
        q: &BigRational,
        lower: i64,
        upper: i64,
    ) -> Result<FiniteSumResult, FiniteSumError> {
        finite_rational_geometric_sum(
            rational,
            variable,
            q,
            &BigInt::from(lower),
            &BigInt::from(upper),
        )
    }

    #[test]
    fn polynomial_geometric_sums_have_independent_difference_certificates() {
        let (k, x) = symbol();
        let p = polynomial(Expr::add([
            Expr::mul([
                Expr::integer(2),
                Expr::pow(Expr::symbol("k"), 2).expect("square"),
            ]),
            Expr::mul([Expr::integer(-3), x.to_expr().expect("x expression")]),
            Expr::integer(1),
        ]));
        let result = finite_polynomial_geometric_sum(
            &p,
            &k,
            &BigRational::new(BigInt::from(3), BigInt::from(2)),
            &BigInt::from(-2),
            &BigInt::from(5),
        )
        .expect("finite polynomial-geometric sum");
        let direct = (-2_i64..=5).fold(BigRational::zero(), |sum, value| {
            let k = BigInt::from(value);
            let polynomial_value = BigRational::from_integer(2 * &k * &k - 3 * &k + 1);
            sum + polynomial_value
                * rational_power(
                    &BigRational::new(BigInt::from(3), BigInt::from(2)),
                    &k,
                    &FiniteSumLimits::default(),
                )
                .expect("small exact power")
        });
        assert_eq!(result.value(), &direct);
        assert_eq!(result.method(), FiniteSumMethod::PolynomialGeometric);
        assert!(
            result
                .certificate()
                .expect("telescoping certificate")
                .verify()
        );
    }

    #[test]
    fn rational_telescoping_and_nonsummable_terms_are_both_usable() {
        let (k, x) = symbol();
        let denominator = x
            .mul(&x.add(&RationalFunction::one()).expect("k+1"))
            .expect("product");
        let telescoping = RationalFunction::one()
            .div(&denominator)
            .expect("rational term");
        let result =
            sum(&telescoping, &k, &BigRational::one(), 1, 8).expect("telescoping rational sum");
        assert_eq!(
            result.value(),
            &BigRational::new(BigInt::from(8), BigInt::from(9))
        );
        assert_eq!(result.method(), FiniteSumMethod::Gosper);
        assert!(
            result
                .certificate()
                .expect("Gosper finite certificate")
                .verify()
        );

        let nonsummable = RationalFunction::one().div(&x).expect("1/k");
        let result =
            sum(&nonsummable, &k, &BigRational::one(), 1, 5).expect("finite exact enumeration");
        assert_eq!(
            result.value(),
            &BigRational::new(BigInt::from(137), BigInt::from(60))
        );
        assert_eq!(result.method(), FiniteSumMethod::DirectEnumeration);
        assert!(result.certificate().is_none());
    }

    #[test]
    fn faulhaber_sums_cover_negative_reversed_bounds_and_zero_terms() {
        let (k, x) = symbol();
        let square = polynomial(Expr::pow(Expr::symbol("k"), 2).expect("square"));
        let forward = finite_polynomial_geometric_sum(
            &square,
            &k,
            &BigRational::one(),
            &BigInt::from(-4),
            &BigInt::from(-1),
        )
        .expect("negative interval");
        assert_eq!(
            forward.value(),
            &BigRational::from_integer(BigInt::from(30))
        );
        assert_eq!(forward.method(), FiniteSumMethod::PowerSumPolynomial);
        assert!(
            forward
                .certificate()
                .expect("power-sum certificate")
                .verify()
        );

        let reversed = finite_polynomial_geometric_sum(
            &square,
            &k,
            &BigRational::one(),
            &BigInt::from(4),
            &BigInt::from(1),
        )
        .expect("Karr reversed interval");
        assert_eq!(
            reversed.value(),
            &BigRational::from_integer(BigInt::from(-13))
        );
        assert!(
            reversed
                .certificate()
                .expect("reversed certificate")
                .verify()
        );

        let zero_at_endpoint =
            sum(&x, &k, &BigRational::one(), -2, 2).expect("polynomial with endpoint zero");
        assert_eq!(zero_at_endpoint.value(), &BigRational::zero());
        assert!(
            zero_at_endpoint
                .certificate()
                .expect("zero endpoint cert")
                .verify()
        );
    }

    #[test]
    fn poles_and_shift_quotient_singularities_are_checked_pointwise() {
        let (k, x) = symbol();
        let pole = RationalFunction::one()
            .div(
                &x.sub(&RationalFunction::from_rational(ratio(2)))
                    .expect("k-2"),
            )
            .expect("1/(k-2)");
        assert!(matches!(
            sum(&pole, &k, &BigRational::one(), 0, 4),
            Err(FiniteSumError::PoleAt { index }) if index == BigInt::from(2)
        ));

        let zero_term = x.clone();
        let result = sum(&zero_term, &k, &BigRational::one(), -1, 1)
            .expect("ratio has a pole at zero, but polynomial difference is regular");
        assert!(
            result
                .certificate()
                .expect("polynomial certificate")
                .verify()
        );
    }

    #[test]
    fn inconclusive_domain_validation_falls_back_and_resource_limits_are_typed() {
        let (k, x) = symbol();
        let half =
            RationalFunction::from_rational(BigRational::new(BigInt::one(), BigInt::from(2)));
        let denominator = x
            .pow(2)
            .expect("k square")
            .sub(&half.pow(2).expect("one quarter"))
            .expect("k squared minus quarter");
        let g = RationalFunction::one()
            .div(&denominator)
            .expect("noninteger poles");
        let g_shift = shift_rational_function(&g, &k, 1).expect("shifted g");
        let term = g_shift.sub(&g).expect("exact rational difference");
        let limits = FiniteSumLimits {
            max_domain_scan: 0,
            max_direct_terms: 2_000,
            ..FiniteSumLimits::default()
        };
        let result = finite_rational_geometric_sum_with_limits(
            &term,
            &k,
            &BigRational::one(),
            &BigInt::from(0),
            &BigInt::from(1_000),
            &limits,
        )
        .expect("pointwise exact fallback");
        assert_eq!(result.method(), FiniteSumMethod::DirectEnumeration);
        assert_eq!(
            result.value(),
            &(BigRational::from_integer(BigInt::from(4))
                + BigRational::new(BigInt::from(4), BigInt::from(4_008_003)))
        );

        let harmonic = RationalFunction::one().div(&x).expect("1/k");
        let limits = FiniteSumLimits {
            max_direct_terms: 2,
            ..FiniteSumLimits::default()
        };
        assert!(matches!(
            finite_rational_geometric_sum_with_limits(
                &harmonic,
                &k,
                &BigRational::one(),
                &BigInt::from(1),
                &BigInt::from(5),
                &limits,
            ),
            Err(FiniteSumError::ResourceLimit(
                FiniteSumResource::DirectTerms { .. }
            ))
        ));

        let square = polynomial(Expr::pow(Expr::symbol("k"), 2).expect("square"));
        let huge_bound = BigInt::one() << 20_000_u32;
        assert!(matches!(
            finite_rational_geometric_sum_with_limits(
                &RationalFunction::from_polynomial(square),
                &k,
                &BigRational::one(),
                &BigInt::zero(),
                &huge_bound,
                &FiniteSumLimits::default().with_max_coefficient_bits(16_384),
            ),
            Err(FiniteSumError::ResourceLimit(
                FiniteSumResource::CoefficientBits { .. }
            ))
        ));
    }

    #[test]
    fn multivariate_input_and_zero_geometric_ratio_are_rejected() {
        let (k, x) = symbol();
        let y = RationalFunction::variable(Symbol::new("y"));
        let multivariate = x.add(&y).expect("x+y");
        assert!(matches!(
            sum(&multivariate, &k, &BigRational::one(), 1, 2),
            Err(FiniteSumError::OtherVariable(_))
        ));
        assert!(matches!(
            sum(&x, &k, &BigRational::zero(), 1, 2),
            Err(FiniteSumError::ZeroGeometricRatio)
        ));
    }
}
