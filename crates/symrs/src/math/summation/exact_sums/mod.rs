//! Exact expression sums, rational Gosper multipliers, and geometric recurrences.

mod input;
#[cfg(test)]
mod tests;

use std::collections::HashMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed};
use symrs_algebra::rational::univariate_prs::{IntegerRootError, has_integer_root_in_interval};
use thiserror::Error;

use crate::math::declarations::{DeclarationError, decide_property};
use crate::math::holonomic::{
    HolonomicLimits, HypergeometricTermError, hypergeometric_shift_quotient,
};
use crate::math::{
    CreativeTelescopingCertificate, CreativeTelescopingError, FiniteSumError, FiniteSumLimits,
    GosperCertificate, GosperError, REAL_NONNEGATIVE_DOMAIN_PREDICATE, RationalFunctionError,
    SpecialFunctionError, SpecialFunctionRequest, creative_telescoping_geometric_sum,
    finite_rational_geometric_sum, gosper_antidifference, normalize_special_function, real_power,
};
use crate::summation::{SumError, power_sum_polynomial};
use crate::{
    Cancelled, DomainCondition, Expr, ExprError, Polynomial, RationalFunction, Symbol,
    UniPolynomial, check_cancelled, substitute,
};

use super::{gosper::cauchy_root_bound, hypergeometric_sum};
pub use input::SumInputLimits;
use input::{bounded_rational, rational_geometric_term};

/// Failure to parse a summand or certify its exact value.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum SummationError {
    #[error(
        "infinite summation requires a finite lower bound and positive infinity as the upper bound"
    )]
    InfiniteEndpoints,
    #[error("infinite summation requires the unguarded lower bound 1")]
    InfiniteStart,
    #[error("infinite summation requires a constant numerator")]
    NonconstantNumerator,
    #[error("infinite summation currently supports p-series summands")]
    NotPSeries,
    #[error("infinite summation currently supports univariate p-series summands")]
    MultivariateSeries,
    #[error("the requested infinite series does not converge as a p-series")]
    DivergentSeries,
    #[error(
        "symbolic bounds require a polynomial summand or a rational hypergeometric antidifference"
    )]
    NoClosedForm,
    #[error("expected a rational expression in {0} or a rational-geometric summand")]
    UnsupportedExpression(String),
    #[error("summation bounds must be exact integers or integer symbols")]
    InvalidBound,
    #[error("ratio must be an unguarded exact rational")]
    InvalidRatio,
    #[error("recurrence index must be a concrete integer")]
    SymbolicIndex,
    #[error("summation index exceeds bit limit")]
    IndexBits,
    #[error("summation exponent exceeds integer range")]
    ExponentRange,
    #[error("summation power exceeds degree limit")]
    PowerDegree,
    #[error("summation power exceeds the coefficient bit limit")]
    PowerBits,
    #[error("summation expression exceeds node limit")]
    NodeLimit,
    #[error("summation expression exceeds traversal limits")]
    Traversal,
    #[error("summation expression exceeds degree limit")]
    Degree,
    #[error("summation expression exceeds coefficient bit limit")]
    CoefficientBits,
    #[error(transparent)]
    Cancelled(#[from] Cancelled),
    #[error(transparent)]
    Declaration(#[from] DeclarationError),
    #[error(transparent)]
    Gosper(#[from] GosperError),
    #[error(transparent)]
    Hypergeometric(#[from] HypergeometricTermError),
    #[error(transparent)]
    Creative(#[from] CreativeTelescopingError),
    #[error(transparent)]
    Finite(#[from] FiniteSumError),
    #[error(transparent)]
    PowerSum(#[from] SumError),
    #[error(transparent)]
    Rational(#[from] RationalFunctionError),
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error(transparent)]
    Special(#[from] SpecialFunctionError),
}

type Result<T> = std::result::Result<T, SummationError>;

/// A summation endpoint: an exact finite expression or a signed infinity.
#[derive(Clone, Debug)]
pub enum SummationBound {
    Finite(Expr),
    PositiveInfinity,
    NegativeInfinity,
}

/// Evaluate an inclusive sum. Concrete endpoints use Karr’s convention for descending ranges.
/// Symbolic telescoping retains its forward-range guard; infinite p-series start at one.
pub fn summation(
    expression: &Expr,
    k: &Symbol,
    lower: SummationBound,
    upper: SummationBound,
    limits: SumInputLimits,
) -> Result<Expr> {
    use SummationBound::{Finite, PositiveInfinity};
    check_cancelled()?;
    let (lower, upper) = match (lower, upper) {
        (Finite(lower), Finite(upper)) => (lower, upper),
        (Finite(lower), PositiveInfinity) => return infinite_sum(expression, k, &lower, limits),
        _ => return Err(SummationError::InfiniteEndpoints),
    };
    let start = summation_bound(&lower, limits)?;
    let end = summation_bound(&upper, limits)?;
    let (rational, geometric) = rational_geometric_term(expression, k, limits)?;
    if let (Some(a), Some(b)) = (&start, &end) {
        let sum = finite_rational_geometric_sum(&rational, k, &geometric, a, b)?;
        return Ok(Expr::from_normalized_rational(sum.value().clone()));
    }
    if geometric.is_one()
        && let Ok(polynomial) = rational.to_polynomial()
    {
        return polynomial_symbolic_sum(&polynomial, lower, &upper);
    }
    let start = start.ok_or(SummationError::NoClosedForm)?;
    rational_symbolic_sum(&rational, &geometric, k, start, upper)
}

/// An expression specifying either a summand or its forward shift quotient.
#[derive(Clone, Debug)]
pub enum GosperInput {
    Term(Expr),
    ShiftQuotient(Expr),
}

/// A checked multiplier and, when supplied, the original term it multiplies.
#[derive(Clone, Debug)]
pub struct GosperSum {
    certificate: GosperCertificate,
    summand: Option<Expr>,
}

impl GosperSum {
    pub fn certificate(&self) -> &GosperCertificate {
        &self.certificate
    }

    /// Compute U(k) f(k) without discarding guards on f(k).
    pub fn antidifference(&self) -> Result<Option<Expr>> {
        let Some(term) = &self.summand else {
            return Ok(None);
        };
        check_cancelled()?;
        Ok(Some(Expr::mul([
            self.certificate.multiplier().to_expr()?,
            term.clone(),
        ])))
    }
}

impl From<GosperCertificate> for GosperSum {
    fn from(certificate: GosperCertificate) -> Self {
        Self {
            certificate,
            summand: None,
        }
    }
}

/// Return `None` only for proven absence of a rational Gosper multiplier.
pub fn gosper_sum(
    input: GosperInput,
    k: &Symbol,
    limits: SumInputLimits,
) -> Result<Option<GosperSum>> {
    check_cancelled()?;
    let (ratio, summand) = match input {
        GosperInput::Term(term) => (
            hypergeometric_shift_quotient(&term, k, HolonomicLimits::default())?,
            Some(term),
        ),
        GosperInput::ShiftQuotient(ratio) => (bounded_rational(&ratio, k, limits)?, None),
    };
    Ok(
        multiplier_certificate(&ratio, k)?.map(|certificate| GosperSum {
            certificate,
            summand,
        }),
    )
}

/// Certify a geometric recurrence from an unguarded exact rational expression.
pub fn geometric_recurrence(ratio: &Expr) -> Result<CreativeTelescopingCertificate> {
    let value = ratio
        .as_rational()
        .filter(|_| ratio.domain_conditions().is_empty())
        .ok_or(SummationError::InvalidRatio)?;
    check_cancelled()?;
    Ok(creative_telescoping_geometric_sum(value)?)
}

/// Check a geometric recurrence at a concrete, nonnegative starting index.
pub fn verify_recurrence_at(
    certificate: &CreativeTelescopingCertificate,
    n: &Expr,
    limits: SumInputLimits,
) -> Result<bool> {
    let index = summation_bound(n, limits)?.ok_or(SummationError::SymbolicIndex)?;
    check_cancelled()?;
    Ok(certificate.verify_at(&index)?)
}

fn multiplier_certificate(
    ratio: &RationalFunction,
    k: &Symbol,
) -> Result<Option<GosperCertificate>> {
    match gosper_antidifference(ratio, k) {
        Ok(certificate) => Ok(Some(certificate)),
        Err(GosperError::NoRationalAntidifference { .. }) => Ok(None),
        Err(err) => Err(err.into()),
    }
}

fn summation_bound(expression: &Expr, limits: SumInputLimits) -> Result<Option<BigInt>> {
    if expression.domain_conditions().is_empty()
        && let Some(value) = expression.as_rational().filter(|value| value.is_integer())
    {
        if value.numer().bits() > limits.max_index_bits {
            return Err(SummationError::IndexBits);
        }
        return Ok(Some(value.to_integer()));
    }
    if expression.without_conditions().as_symbol().is_some()
        && (expression.domain_conditions().is_empty()
            || decide_property(expression, "integer")? == Some(true))
    {
        return Ok(None);
    }
    Err(SummationError::InvalidBound)
}

fn polynomial_symbolic_sum(polynomial: &Polynomial, lower: Expr, upper: &Expr) -> Result<Expr> {
    let lower_endpoint = Expr::add([lower, Expr::integer(-1)]);
    let mut terms = Vec::new();
    for (exponents, coefficient) in polynomial.terms() {
        check_cancelled()?;
        let degree = exponents.first().copied().unwrap_or(0);
        let high = power_sum_polynomial(degree, upper)?;
        let low = power_sum_polynomial(degree, &lower_endpoint)?;
        let difference = Expr::add([high, Expr::mul([Expr::integer(-1), low])]);
        terms.push(Expr::mul([
            Expr::from_normalized_rational(coefficient.clone()),
            difference,
        ]));
    }
    Ok(Expr::add(terms))
}

// Only a concrete lower and symbolic upper endpoint reach this path. Both A(k) and
// the multiplier must be regular at every forward endpoint, including upper + 1.
fn rational_symbolic_sum(
    rational: &RationalFunction,
    geometric: &BigRational,
    k: &Symbol,
    start: BigInt,
    upper: Expr,
) -> Result<Expr> {
    let ratio = hypergeometric_sum::hypergeometric_shift_quotient(rational, k, geometric)?;
    let certificate = multiplier_certificate(&ratio, k)?.ok_or(SummationError::NoClosedForm)?;
    let multiplier = certificate.multiplier();
    let limits = FiniteSumLimits::default();
    for denominator in [rational.denominator(), multiplier.denominator()] {
        check_cancelled()?;
        let denominator = UniPolynomial::from_polynomial(denominator, k, limits.gosper.max_degree)
            .map_err(|_| SummationError::NoClosedForm)?;
        if !pole_free(&denominator, &start, None, limits.max_domain_scan)? {
            return Err(SummationError::NoClosedForm);
        }
    }
    let multiplier = multiplier.to_expr()?;
    let rational = rational.to_expr()?;
    let at = |point: Expr| -> Result<Expr> {
        let replacements = HashMap::from([(Expr::symbol(k.name()), point.clone())]);
        let multiplier = substitute(&multiplier, &replacements)?;
        let rational = substitute(&rational, &replacements)?;
        let geometric = if geometric.is_one() {
            Expr::integer(1)
        } else if let Some(exponent) = point
            .as_rational()
            .filter(|value| value.is_integer())
            .map(BigRational::to_integer)
        {
            exact_geometric_power(geometric, &exponent)?
        } else {
            real_power(Expr::from_normalized_rational(geometric.clone()), point)
        };
        Ok(Expr::mul([multiplier, rational, geometric]))
    };
    let next = Expr::add([upper, Expr::integer(1)]);
    let lower = Expr::integer(start);
    let high = at(next.clone())?;
    let low = at(lower.clone())?;
    let value = Expr::add([high, Expr::mul([Expr::integer(-1), low])]);
    let range = Expr::add([next, Expr::mul([Expr::integer(-1), lower])]);
    Ok(value.with_conditions([DomainCondition::predicate(
        REAL_NONNEGATIVE_DOMAIN_PREDICATE,
        [range],
    )]))
}

fn exact_geometric_power(base: &BigRational, exponent: &BigInt) -> Result<Expr> {
    let base_bits = base.numer().bits().max(base.denom().bits()).max(1);
    if BigInt::from(base_bits) * exponent.abs() > BigInt::from(u64::MAX) {
        return Err(SummationError::PowerBits);
    }
    Ok(Expr::pow(
        Expr::from_normalized_rational(base.clone()),
        exponent.clone(),
    )?)
}

// A symbolic endpoint requires excluding every integer root through the Cauchy bound.
fn pole_free(
    denominator: &UniPolynomial,
    lower: &BigInt,
    upper: Option<&BigInt>,
    scan_limit: usize,
) -> Result<bool> {
    let Some(degree) = denominator.degree() else {
        return Ok(false);
    };
    if degree == 0 {
        return Ok(true);
    }
    let bound;
    let high = match upper {
        Some(high) => high,
        None => {
            bound = cauchy_root_bound(denominator)?.to_integer();
            &bound
        }
    };
    match has_integer_root_in_interval(denominator, lower, high, scan_limit) {
        Ok(root) => Ok(root.is_none()),
        Err(IntegerRootError::Inconclusive) => Ok(false),
        Err(IntegerRootError::Cancelled(reason)) => Err(reason.into()),
    }
}

fn infinite_sum(
    expression: &Expr,
    k: &Symbol,
    lower: &Expr,
    limits: SumInputLimits,
) -> Result<Expr> {
    if lower.as_rational().is_none_or(|value| !value.is_one())
        || !lower.domain_conditions().is_empty()
    {
        return Err(SummationError::InfiniteStart);
    }
    let rational = bounded_rational(expression, k, limits)?;
    if rational.is_zero() {
        return Ok(Expr::integer(0));
    }
    let numerator = rational.numerator();
    let mut terms = numerator.terms();
    let Some((powers, coefficient)) = terms.next() else {
        return Err(SummationError::NonconstantNumerator);
    };
    if terms.next().is_some() || powers.iter().any(|&power| power != 0) {
        return Err(SummationError::NonconstantNumerator);
    }
    let denominator = rational.denominator();
    let index = denominator
        .variables()
        .iter()
        .position(|variable| variable == k)
        .ok_or(SummationError::NotPSeries)?;
    let mut terms = denominator.terms();
    let (powers, scale) = terms.next().ok_or(SummationError::NotPSeries)?;
    if powers
        .iter()
        .enumerate()
        .any(|(i, &power)| i != index && power != 0)
    {
        return Err(SummationError::MultivariateSeries);
    }
    if terms.next().is_some() || powers[index] == 0 {
        return Err(SummationError::NotPSeries);
    }
    let order = i32::try_from(powers[index]).map_err(|_| SummationError::ExponentRange)?;
    if order < 2 {
        return Err(SummationError::DivergentSeries);
    }
    let zeta = normalize_special_function(SpecialFunctionRequest::Zeta(order))?;
    Ok(Expr::mul([
        Expr::from_normalized_rational(coefficient / scale),
        zeta,
    ]))
}
