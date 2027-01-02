//! Endpoint-certified symbolic power sums and bounded rational-hypergeometric sums.

use std::collections::HashMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use thiserror::Error;

use crate::math::hypergeometric_sum::{
    FiniteDifferenceCertificate, FiniteSumError, FiniteSumLimits, FiniteSumMethod,
    finite_rational_geometric_sum_with_limits,
};
use crate::math::rational_function::RationalFunction;
use crate::summation::{SumError, power_sum_polynomial};
use crate::{Expr, Polynomial, Symbol, substitute};

/// A parameter-domain condition over integer upper bounds.
///
/// The named parameter is interpreted as an integer and must be at least the
/// stored lower bound. This is deliberately separate from scalar Expr guards:
/// integer membership is a discrete summation condition, not a real-valued
/// domain predicate.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct IntegerIndexDomain {
    variable: Symbol,
    lower_bound: BigInt,
}

impl IntegerIndexDomain {
    fn new(variable: Symbol, lower_bound: BigInt) -> Self {
        Self {
            variable,
            lower_bound,
        }
    }

    /// Symbol used as the integer upper-bound parameter.
    pub fn variable(&self) -> &Symbol {
        &self.variable
    }

    /// Inclusive lower bound required of the integer parameter.
    pub fn lower_bound(&self) -> &BigInt {
        &self.lower_bound
    }

    /// Whether an integer parameter value satisfies this condition.
    pub fn contains(&self, value: &BigInt) -> bool {
        value >= &self.lower_bound
    }
}

/// A symbolic Faulhaber formula for the sum from one through an integer bound.
#[derive(Clone, Debug)]
pub struct SymbolicPowerSumFormula {
    degree: u32,
    variable: Symbol,
    expression: Expr,
    index_domain: IntegerIndexDomain,
    endpoint_certificate: PowerSumEndpointCertificate,
}

impl SymbolicPowerSumFormula {
    /// Exponent in the summand k^degree.
    pub fn degree(&self) -> u32 {
        self.degree
    }

    /// Integer upper-bound parameter.
    pub fn variable(&self) -> &Symbol {
        &self.variable
    }

    /// Exact polynomial extension of sum(k^degree, k=1..n).
    ///
    /// The formula is only asserted to equal the finite sum when the separate
    /// index-domain condition is satisfied.
    pub fn expression(&self) -> &Expr {
        &self.expression
    }

    /// Required integer domain for the upper-bound parameter, namely n >= 0.
    pub fn index_domain(&self) -> &IntegerIndexDomain {
        &self.index_domain
    }

    /// Exact base-value and discrete-difference evidence for the formula.
    pub fn endpoint_certificate(&self) -> &PowerSumEndpointCertificate {
        &self.endpoint_certificate
    }

    /// Rechecks the domain/certificate association and exact polynomial identity.
    pub fn verify(&self) -> bool {
        self.index_domain.variable == self.variable
            && self.index_domain.lower_bound == self.endpoint_certificate.base_index
            && self.endpoint_certificate.verify(&self.expression)
    }
}

/// Certificate that a power-sum polynomial has the right base and endpoint step.
///
/// Verification proves the polynomial identity S(n)-S(n-1)=n^degree in the
/// exact sparse polynomial ring and checks S(base_index)=base_value.
#[derive(Clone, Debug)]
pub struct PowerSumEndpointCertificate {
    degree: u32,
    variable: Symbol,
    base_index: BigInt,
    base_value: BigRational,
}

impl PowerSumEndpointCertificate {
    /// Exponent in the certified summand.
    pub fn degree(&self) -> u32 {
        self.degree
    }

    /// The endpoint used to establish the initial value.
    pub fn base_index(&self) -> &BigInt {
        &self.base_index
    }

    /// Exact value of the summatory polynomial at the base endpoint.
    pub fn base_value(&self) -> &BigRational {
        &self.base_value
    }

    /// Verifies the base endpoint and exact discrete-difference identity.
    pub fn verify(&self, expression: &Expr) -> bool {
        if self.degree > crate::summation::MAX_POWER_SUM_DEGREE
            || self.base_index != BigInt::zero()
            || !self.base_value.is_zero()
        {
            return false;
        }
        let variable = Expr::symbol(self.variable.name());
        let previous_index = Expr::add([variable.clone(), Expr::integer(-1)]);
        let Ok(previous_value) = substitute(
            expression,
            &HashMap::from([(variable.clone(), previous_index)]),
        ) else {
            return false;
        };
        let difference = Expr::add([
            expression.clone(),
            Expr::mul([Expr::integer(-1), previous_value]),
        ]);
        let Ok(expected_difference) = Expr::pow(variable.clone(), BigInt::from(self.degree)) else {
            return false;
        };
        let (Ok(actual), Ok(expected), Ok(base_polynomial)) = (
            Polynomial::from_expr(&difference),
            Polynomial::from_expr(&expected_difference),
            Polynomial::from_expr(expression),
        ) else {
            return false;
        };
        actual == expected
            && base_polynomial
                .evaluate(&HashMap::from([(
                    self.variable.clone(),
                    self.base_index.clone(),
                )]))
                .is_ok_and(|value| value == self.base_value)
    }
}

/// Constructs the exact Faulhaber polynomial for sum(k^degree, k=1..n).
///
/// The returned formula carries the explicit integer condition n >= 0 and an
/// exact endpoint certificate. Degree is limited by MAX_POWER_SUM_DEGREE.
pub fn symbolic_power_sum(
    degree: u32,
    variable: &Symbol,
) -> Result<SymbolicPowerSumFormula, FiniteSumCertificateError> {
    let upper = Expr::symbol(variable.name());
    let expression = power_sum_polynomial(degree, &upper)?;
    let certificate = PowerSumEndpointCertificate {
        degree,
        variable: variable.clone(),
        base_index: BigInt::zero(),
        base_value: BigRational::zero(),
    };
    let formula = SymbolicPowerSumFormula {
        degree,
        variable: variable.clone(),
        expression,
        index_domain: IntegerIndexDomain::new(variable.clone(), BigInt::zero()),
        endpoint_certificate: certificate,
    };
    if !formula.verify() {
        return Err(FiniteSumCertificateError::InvalidPowerSumCertificate);
    }
    Ok(formula)
}

/// An inclusive integer interval; lower > upper denotes the empty interval.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct IntegerIndexRange {
    lower: BigInt,
    upper: BigInt,
}

impl IntegerIndexRange {
    /// Creates a closed integer interval, including the empty case lower > upper.
    pub fn new(lower: BigInt, upper: BigInt) -> Self {
        Self { lower, upper }
    }

    /// Inclusive first index, or the lower endpoint of an empty interval.
    pub fn lower_bound(&self) -> &BigInt {
        &self.lower
    }

    /// Inclusive last index, or the upper endpoint of an empty interval.
    pub fn upper_bound(&self) -> &BigInt {
        &self.upper
    }

    /// True exactly when no integer lies in the interval.
    pub fn is_empty(&self) -> bool {
        self.lower > self.upper
    }

    /// Whether an integer belongs to this closed interval.
    pub fn contains(&self, value: &BigInt) -> bool {
        !self.is_empty() && value >= &self.lower && value <= &self.upper
    }
}

/// Endpoint evidence attached to a concrete bounded hypergeometric sum.
#[derive(Clone, Debug)]
pub enum EndpointCertificate {
    /// The requested interval is empty, so its sum is exactly zero.
    EmptyRange,
    /// The rational summand is identically zero on the requested range.
    ZeroSummand,
    /// The exact finite-difference certificate evaluates both inclusive endpoints.
    Telescoping(Box<FiniteDifferenceCertificate>),
}

/// A bounded exact sum whose range and endpoint verification travel together.
#[derive(Clone, Debug)]
pub struct CertifiedFiniteSum {
    variable: Symbol,
    rational_part: RationalFunction,
    geometric_ratio: BigRational,
    range: IntegerIndexRange,
    value: BigRational,
    method: FiniteSumMethod,
    endpoint_certificate: EndpointCertificate,
    limits: FiniteSumLimits,
}

impl CertifiedFiniteSum {
    /// Exact rational value of the bounded sum.
    pub fn value(&self) -> &BigRational {
        &self.value
    }

    /// Exact algorithm used for this bounded result.
    pub fn method(&self) -> FiniteSumMethod {
        self.method
    }

    /// Integer index variable in the summand.
    pub fn variable(&self) -> &Symbol {
        &self.variable
    }

    /// Inclusive range that defines the summation domain.
    pub fn index_range(&self) -> &IntegerIndexRange {
        &self.range
    }

    /// Exact factor A(k) in the represented summand A(k) q^k.
    pub fn rational_part(&self) -> &RationalFunction {
        &self.rational_part
    }

    /// Exact rational geometric ratio q.
    pub fn geometric_ratio(&self) -> &BigRational {
        &self.geometric_ratio
    }

    /// Certificate for the empty range, zero term, or telescoped endpoints.
    pub fn endpoint_certificate(&self) -> &EndpointCertificate {
        &self.endpoint_certificate
    }

    /// Rechecks endpoint evidence under the limits used to construct the result.
    pub fn verify(&self) -> bool {
        if self.geometric_ratio.is_zero() {
            return false;
        }
        match &self.endpoint_certificate {
            EndpointCertificate::EmptyRange => {
                self.range.is_empty()
                    && self.value.is_zero()
                    && self.method == FiniteSumMethod::Empty
            }
            EndpointCertificate::ZeroSummand => {
                !self.range.is_empty()
                    && self.rational_part.is_zero()
                    && self.value.is_zero()
                    && self.method == FiniteSumMethod::ZeroTerm
            }
            EndpointCertificate::Telescoping(certificate) => {
                !self.range.is_empty()
                    && !self.rational_part.is_zero()
                    && certificate.rational_part() == &self.rational_part
                    && certificate.geometric_ratio() == &self.geometric_ratio
                    && self.method != FiniteSumMethod::DirectEnumeration
                    && self.method != FiniteSumMethod::Empty
                    && self.method != FiniteSumMethod::ZeroTerm
                    && certificate.verify_with_limits(&self.limits)
            }
        }
    }
}

/// Errors from constructing endpoint-certified finite-sum results.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum FiniteSumCertificateError {
    /// Exact symbolic power-sum construction exceeded a resource limit.
    #[error(transparent)]
    PowerSum(#[from] SumError),
    /// Existing exact rational-geometric summation rejected the input or limit.
    #[error(transparent)]
    FiniteSum(#[from] FiniteSumError),
    /// Bounded evaluation succeeded only by enumeration, not by a closed form.
    #[error("bounded finite sum has no supported telescoping closed form")]
    NoTelescopingClosedForm,
    /// An exact identity or endpoint check failed during construction.
    #[error("finite-sum endpoint certificate construction failed")]
    InvalidPowerSumCertificate,
    /// An expected finite-difference certificate did not verify.
    #[error("finite-difference endpoint certificate verification failed")]
    InvalidFiniteDifferenceCertificate,
}

/// Builds a bounded exact sum of A(k) q^k with default resource limits.
///
/// For nonempty ranges, only results with an exact Gosper or polynomial
/// antidifference are returned. A successful direct-enumeration fallback is
/// rejected because it is not a closed form. Empty intervals and zero terms
/// receive their own exact certificates. Unlike the lower-level Karr API,
/// this wrapper uses the conventional empty-sum rule whenever lower > upper.
pub fn certified_hypergeometric_sum(
    rational_part: &RationalFunction,
    variable: &Symbol,
    geometric_ratio: &BigRational,
    lower: &BigInt,
    upper: &BigInt,
) -> Result<CertifiedFiniteSum, FiniteSumCertificateError> {
    certified_hypergeometric_sum_with_limits(
        rational_part,
        variable,
        geometric_ratio,
        lower,
        upper,
        &FiniteSumLimits::default(),
    )
}

/// Limit-configurable form of certified_hypergeometric_sum.
pub fn certified_hypergeometric_sum_with_limits(
    rational_part: &RationalFunction,
    variable: &Symbol,
    geometric_ratio: &BigRational,
    lower: &BigInt,
    upper: &BigInt,
    limits: &FiniteSumLimits,
) -> Result<CertifiedFiniteSum, FiniteSumCertificateError> {
    let range = IntegerIndexRange::new(lower.clone(), upper.clone());
    if range.is_empty() {
        let empty_lower = BigInt::zero();
        let empty_upper = -BigInt::one();
        finite_rational_geometric_sum_with_limits(
            rational_part,
            variable,
            geometric_ratio,
            &empty_lower,
            &empty_upper,
            limits,
        )?;
        return Ok(CertifiedFiniteSum {
            variable: variable.clone(),
            rational_part: rational_part.clone(),
            geometric_ratio: geometric_ratio.clone(),
            range,
            value: BigRational::zero(),
            method: FiniteSumMethod::Empty,
            endpoint_certificate: EndpointCertificate::EmptyRange,
            limits: *limits,
        });
    }

    let result = finite_rational_geometric_sum_with_limits(
        rational_part,
        variable,
        geometric_ratio,
        lower,
        upper,
        limits,
    )?;
    if rational_part.is_zero() {
        return Ok(CertifiedFiniteSum {
            variable: variable.clone(),
            rational_part: rational_part.clone(),
            geometric_ratio: geometric_ratio.clone(),
            range,
            value: result.value().clone(),
            method: FiniteSumMethod::ZeroTerm,
            endpoint_certificate: EndpointCertificate::ZeroSummand,
            limits: *limits,
        });
    }
    let Some(certificate) = result.certificate() else {
        return Err(FiniteSumCertificateError::NoTelescopingClosedForm);
    };
    if !certificate.verify_with_limits(limits) {
        return Err(FiniteSumCertificateError::InvalidFiniteDifferenceCertificate);
    }
    Ok(CertifiedFiniteSum {
        variable: variable.clone(),
        rational_part: rational_part.clone(),
        geometric_ratio: geometric_ratio.clone(),
        range,
        value: result.value().clone(),
        method: result.method(),
        endpoint_certificate: EndpointCertificate::Telescoping(Box::new(certificate.clone())),
        limits: *limits,
    })
}

#[cfg(test)]
mod tests {
    use super::{
        EndpointCertificate, FiniteSumCertificateError, IntegerIndexRange,
        certified_hypergeometric_sum, symbolic_power_sum,
    };
    use crate::math::{
        FiniteSumError, FiniteSumLimits, FiniteSumMethod, FiniteSumResource, integrate_rational,
    };
    use crate::summation::SumError;
    use crate::{Expr, Polynomial, RationalFunction, Symbol, differentiate};
    use num_bigint::BigInt;
    use num_rational::BigRational;
    use num_traits::{One, Zero};

    fn integer(value: i64) -> BigRational {
        BigRational::from_integer(BigInt::from(value))
    }

    fn evaluate_polynomial(expression: &Expr, variable: &Symbol, value: i64) -> BigRational {
        Polynomial::from_expr(expression)
            .unwrap()
            .evaluate(&[(variable.clone(), BigInt::from(value))].into())
            .unwrap()
    }

    #[test]
    fn symbolic_power_sum_has_base_difference_and_nonnegative_domain() {
        let n = Symbol::new("n");
        let formula = symbolic_power_sum(2, &n).unwrap();
        assert!(formula.verify());
        assert_eq!(formula.index_domain().lower_bound(), &BigInt::zero());
        assert!(formula.index_domain().contains(&BigInt::zero()));
        assert!(!formula.index_domain().contains(&BigInt::from(-1)));
        assert_eq!(
            evaluate_polynomial(formula.expression(), &n, 0),
            BigRational::zero()
        );
        assert_eq!(evaluate_polynomial(formula.expression(), &n, 1), integer(1));
        assert_eq!(
            evaluate_polynomial(formula.expression(), &n, 3),
            integer(14)
        );
        assert!(formula.endpoint_certificate().verify(formula.expression()));
    }

    #[test]
    fn power_sum_closed_form_flows_through_existing_integration_and_differentiation() {
        let n = Symbol::new("n");
        let formula = symbolic_power_sum(2, &n).unwrap();
        let rational_function = RationalFunction::from_expr_algebraic(formula.expression())
            .expect("power sum is a rational polynomial");
        let integral = integrate_rational(&rational_function, &n)
            .expect("existing rational integrator accepts the polynomial extension");
        integral
            .verify_derivative(&rational_function)
            .expect("existing exact derivative certificate");
        let primitive = integral.to_expr().expect("polynomial primitive expression");
        assert_eq!(
            differentiate(&primitive, &n).expect("existing differentiator accepts primitive"),
            formula.expression().clone()
        );
    }

    #[test]
    fn polynomial_geometric_sum_certifies_inclusive_endpoints() {
        let k = Symbol::new("k");
        let polynomial = Polynomial::from_expr(&Expr::symbol("k")).unwrap();
        let sum = certified_hypergeometric_sum(
            &RationalFunction::from_polynomial(polynomial),
            &k,
            &integer(2),
            &BigInt::zero(),
            &BigInt::from(3),
        )
        .unwrap();
        assert_eq!(sum.value(), &integer(34));
        assert_eq!(sum.method(), FiniteSumMethod::PolynomialGeometric);
        assert!(sum.index_range().contains(&BigInt::zero()));
        assert!(sum.index_range().contains(&BigInt::from(3)));
        assert!(!sum.index_range().contains(&BigInt::from(4)));
        assert!(matches!(
            sum.endpoint_certificate(),
            EndpointCertificate::Telescoping(_)
        ));
        assert!(sum.verify());
    }

    #[test]
    fn rational_shift_sum_certifies_gosper_endpoints_and_poles() {
        let k = Symbol::new("k");
        let k_expr = Expr::symbol("k");
        let denominator = Polynomial::from_expr(&Expr::mul([
            Expr::add([k_expr.clone(), Expr::integer(1)]),
            Expr::add([k_expr, Expr::integer(2)]),
        ]))
        .unwrap();
        let rational_part = RationalFunction::new(Polynomial::one(), denominator).unwrap();
        let sum = certified_hypergeometric_sum(
            &rational_part,
            &k,
            &BigRational::one(),
            &BigInt::zero(),
            &BigInt::from(4),
        )
        .unwrap();
        assert_eq!(
            sum.value(),
            &BigRational::new(BigInt::from(5), BigInt::from(6))
        );
        assert_eq!(sum.method(), FiniteSumMethod::Gosper);
        assert!(sum.verify());

        let pole_error = certified_hypergeometric_sum(
            &RationalFunction::new(
                Polynomial::one(),
                Polynomial::from_expr(&Expr::add([Expr::symbol("k"), Expr::integer(1)])).unwrap(),
            )
            .unwrap(),
            &k,
            &BigRational::one(),
            &BigInt::from(-1),
            &BigInt::from(2),
        );
        assert!(matches!(
            pole_error,
            Err(FiniteSumCertificateError::FiniteSum(
                FiniteSumError::PoleAt { index }
            )) if index == BigInt::from(-1)
        ));
    }

    #[test]
    fn empty_ranges_are_certified_and_non_telescoping_fallback_is_not_a_closed_form() {
        let k = Symbol::new("k");
        let harmonic_term = RationalFunction::new(
            Polynomial::one(),
            Polynomial::from_expr(&Expr::add([Expr::symbol("k"), Expr::integer(1)])).unwrap(),
        )
        .unwrap();
        let empty = certified_hypergeometric_sum(
            &harmonic_term,
            &k,
            &BigRational::one(),
            &BigInt::from(5),
            &BigInt::from(4),
        )
        .unwrap();
        assert_eq!(empty.value(), &BigRational::zero());
        assert!(empty.index_range().is_empty());
        assert_eq!(empty.method(), FiniteSumMethod::Empty);
        assert!(matches!(
            empty.endpoint_certificate(),
            EndpointCertificate::EmptyRange
        ));
        assert!(empty.verify());
        assert!(
            !IntegerIndexRange::new(BigInt::from(5), BigInt::from(4)).contains(&BigInt::from(5))
        );

        assert!(matches!(
            certified_hypergeometric_sum(
                &harmonic_term,
                &k,
                &BigRational::one(),
                &BigInt::zero(),
                &BigInt::from(3),
            ),
            Err(FiniteSumCertificateError::NoTelescopingClosedForm)
        ));

        let tight_limits = FiniteSumLimits {
            max_direct_terms: 0,
            ..FiniteSumLimits::default()
        };
        assert!(matches!(
            super::certified_hypergeometric_sum_with_limits(
                &harmonic_term,
                &k,
                &BigRational::one(),
                &BigInt::zero(),
                &BigInt::from(3),
                &tight_limits,
            ),
            Err(FiniteSumCertificateError::FiniteSum(
                FiniteSumError::ResourceLimit(FiniteSumResource::DirectTerms { .. })
            ))
        ));

        assert!(matches!(
            symbolic_power_sum(crate::summation::MAX_POWER_SUM_DEGREE + 1, &k),
            Err(FiniteSumCertificateError::PowerSum(
                SumError::DegreeLimit { .. }
            ))
        ));
    }
}
