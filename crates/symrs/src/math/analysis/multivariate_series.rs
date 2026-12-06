//! Total-degree Taylor polynomials and formal univariate Laurent arithmetic.

#![allow(clippy::mutable_key_type)] // Expr hashes do not depend on their derived hash cache.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, HashMap};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use symrs_algebra::BinaryPrecision;
use symrs_algebra::ball::enclose_expr;
use thiserror::Error;

use super::calculus::{
    DifferentiationError, REAL_ARCSINH_DOMAIN_PREDICATE,
    REAL_CLOSED_UNIT_INTERVAL_DOMAIN_PREDICATE, REAL_POSITIVE_DOMAIN_PREDICATE, differentiate,
};
pub use super::laurent::series_at_positive_infinity;
use super::laurent::{LaurentError, laurent_series};
use super::series::MAX_TAYLOR_SERIES_POWER_EXPONENT;
use crate::math::simplify::radical_simplification::{combine_fractional_powers, radsimp};
use crate::math::special::erf::{REAL_ERF_DOMAIN_PREDICATE, erf};
use crate::math::special::gamma::{GammaError, REAL_GAMMA_DOMAIN_PREDICATE, digamma, gamma};
use crate::math::special::polygamma::{PolyGammaError, polygamma};
use crate::math::{
    RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE, REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE,
    REAL_POWER_DOMAIN_PREDICATE, REAL_RATIONAL_POWER_DOMAIN_PREDICATE, exact_equal,
    is_exact_negative, is_exact_positive,
};
use crate::{
    DomainCondition, ExactConstant, Expr, ExprError, ExprExt, ExprView, PredicateDecision, Symbol,
};

const MAX_TOTAL_ORDER: usize = 32;
const MAX_TAYLOR_VARIABLES: usize = 32;
const MAX_TAYLOR_TERMS: usize = 4096;
const MAX_TAYLOR_NODES: usize = 512;
const MAX_FORMAL_TERMS: usize = 4096;

/// An exact polynomial in the centered variables and its total-degree remainder.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MultivariateTaylorSeries {
    point: Vec<(Symbol, Expr)>,
    polynomial: Expr,
    remainder_order: usize,
}

#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum MultivariateTaylorError {
    #[error("the expansion point must specify at least one variable, each exactly once")]
    InvalidVariables,
    #[error("a center must be independent of all expansion variables")]
    DependentCenter,
    #[error("the Taylor order, term count, expression size, or power exceeds the work limit")]
    WorkLimit,
    #[error("no multivariate Taylor rule for {0}")]
    UnsupportedExpression(String),
    #[error("the expansion point is not certified in the interior of the expression domain")]
    UncertifiedDomain,
    #[error(transparent)]
    Gamma(#[from] GammaError),
    #[error(transparent)]
    PolyGamma(#[from] PolyGammaError),
    #[error(transparent)]
    Differentiation(#[from] DifferentiationError),
    #[error(transparent)]
    Expression(#[from] ExprError),
}

/// The first unknown exponent in a formal Laurent series around zero.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BigO(i32);

/// A finite exact rational Laurent polynomial, optionally with an unknown tail.
///
/// All exponents below the cutoff are known (omissions are zero). There is no
/// convergence or pointwise domain claim. Operations are bounded to 4096 retained
/// terms, 4096 quotient steps, and absolute integer powers at most 4096.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AsymptoticSeries {
    variable: Symbol,
    terms: BTreeMap<i32, BigRational>,
    remainder: Option<BigO>,
}

#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum AsymptoticSeriesError {
    #[error("coefficient at exponent {0} is not below the Big-O cutoff")]
    CoefficientInRemainder(i32),
    #[error("a formal coefficient has a zero denominator")]
    InvalidCoefficient,
    #[error("series use different variables")]
    DifferentVariables,
    #[error("divisor must have a known nonzero leading coefficient")]
    NonInvertibleDivisor,
    #[error("an infinite quotient requires a finite input precision")]
    InfiniteQuotient,
    #[error("composition needs positive inner valuation or an outer value at zero")]
    InvalidComposition,
    #[error("the antiderivative may contain a logarithm")]
    LogarithmicIntegral,
    #[error("a series exponent or cutoff does not fit in i32")]
    ExponentOverflow,
    #[error("the formal series term, division step, or power count exceeds the work limit")]
    WorkLimit,
}

impl MultivariateTaylorSeries {
    /// The expansion point, in the order supplied by the caller.
    pub fn point(&self) -> &[(Symbol, Expr)] {
        &self.point
    }

    /// The first omitted total degree, corresponding to `O(||x - point||^n)`.
    pub fn remainder_order(&self) -> usize {
        self.remainder_order
    }

    /// Returns only the retained polynomial, with the original domain guards.
    pub fn to_expr(&self) -> Expr {
        self.polynomial.clone()
    }
}

/// Computes the exact Taylor polynomial through inclusive total degree `total_order`.
///
/// Supports real parameters, rational and real named constants, sums, products,
/// integer powers, and selected elementary and special functions. Centers can be
/// symbolic but must not depend on any of the expansion variables. A partial
/// function must be certified at the center; unknown heads and opaque domain
/// conditions are rejected. The local statement is for each fixed real parameter value.
///
/// # Errors
/// Returns an error for an invalid point, unsupported expression or domain, or
/// an order or variable count above 32, more than 4096 possible terms, or an
/// excessively large source or intermediate derivative.
pub fn multivariate_taylor(
    expression: &Expr,
    point: &[(Symbol, Expr)],
    total_order: usize,
) -> Result<MultivariateTaylorSeries, MultivariateTaylorError> {
    let variables: BTreeSet<_> = point.iter().map(|(variable, _)| variable.clone()).collect();
    if point.is_empty() || variables.len() != point.len() {
        return Err(MultivariateTaylorError::InvalidVariables);
    }
    check_taylor_budget(point.len(), total_order)?;
    let mut centers = BTreeMap::new();
    let mut shifts = Vec::with_capacity(point.len());
    let mut conditions = BTreeSet::new();
    for (variable, center) in point {
        check_taylor_size(center)?;
        if center
            .free_symbols_iter()
            .any(|symbol| variables.contains(symbol))
        {
            return Err(MultivariateTaylorError::DependentCenter);
        }
        let value = certify_center(center, &BTreeMap::new(), &mut conditions)?;
        shifts.push((
            variable.clone(),
            Expr::add([
                Expr::symbol(variable.name()),
                Expr::mul([Expr::integer(-1), value.clone()]),
            ]),
        ));
        centers.insert(variable.clone(), value);
    }
    check_taylor_size(expression)?;
    certify_center(expression, &centers, &mut conditions)?;
    let seed = collapse_integer_powers_of_rational_powers(expression);
    let mut terms = Vec::new();
    collect_taylor_terms(
        seed,
        &shifts,
        total_order,
        &centers,
        &Expr::integer(1),
        &mut terms,
    )?;
    Ok(MultivariateTaylorSeries {
        point: point.to_vec(),
        polynomial: Expr::add(terms).with_conditions(conditions),
        remainder_order: total_order + 1,
    })
}

impl BigO {
    /// Creates a cutoff at the given signed exponent.
    pub fn new(order: i32) -> Self {
        Self(order)
    }

    /// The first exponent not determined by the retained polynomial.
    pub fn order(self) -> i32 {
        self.0
    }
}

impl AsymptoticSeries {
    /// Builds a formal series; duplicate exponents add, and zeros are omitted.
    ///
    /// # Errors
    /// Rejects invalid rationals, nonzero terms at or above the cutoff, and oversized results.
    pub fn new(
        variable: Symbol,
        terms: impl IntoIterator<Item = (i32, BigRational)>,
        remainder: Option<BigO>,
    ) -> Result<Self, AsymptoticSeriesError> {
        let mut result = Self::empty(variable, remainder);
        for (exponent, coefficient) in terms {
            let (numerator, denominator) = coefficient.into_raw();
            if denominator.is_zero() {
                return Err(AsymptoticSeriesError::InvalidCoefficient);
            }
            let coefficient = BigRational::new(numerator, denominator);
            if coefficient.is_zero() {
                continue;
            }
            if remainder.is_some_and(|order| exponent >= order.0) {
                return Err(AsymptoticSeriesError::CoefficientInRemainder(exponent));
            }
            accumulate(&mut result.terms, exponent, coefficient);
        }
        ensure_formal_size(result.terms.len())?;
        Ok(result)
    }

    /// Expands a supported expression at zero through inclusive order `order`.
    /// This imports the formal coefficients and cutoff, not the domain certificate.
    ///
    /// # Errors
    /// Returns the same errors as [`laurent_series`].
    pub fn from_expr(
        expression: &Expr,
        variable: &Symbol,
        order: usize,
    ) -> Result<Self, LaurentError> {
        let series = laurent_series(expression, variable, order)?;
        let cutoff =
            i32::try_from(series.remainder_order()).expect("bounded Laurent expansion order");
        Ok(Self {
            variable: variable.clone(),
            terms: series.coefficients().clone(),
            remainder: Some(BigO(cutoff)),
        })
    }

    /// The formal variable.
    pub fn variable(&self) -> &Symbol {
        &self.variable
    }

    /// Returns the coefficient, including known zeros, or `None` for an unknown term.
    pub fn coefficient(&self, exponent: i32) -> Option<BigRational> {
        if self.remainder.is_some_and(|order| exponent >= order.0) {
            return None;
        }
        Some(
            self.terms
                .get(&exponent)
                .cloned()
                .unwrap_or_else(BigRational::zero),
        )
    }

    /// The unknown tail, or `None` if the Laurent polynomial is exact.
    pub fn remainder(&self) -> Option<BigO> {
        self.remainder
    }

    /// Adds series in the same variable through their common known precision.
    ///
    /// # Errors
    /// Returns an error for mismatched variables or an oversized result.
    pub fn add(&self, rhs: &Self) -> Result<Self, AsymptoticSeriesError> {
        self.linear_combination(rhs, false)
    }

    /// Subtracts series in the same variable through their common known precision.
    ///
    /// # Errors
    /// Returns an error for mismatched variables or an oversized result.
    pub fn sub(&self, rhs: &Self) -> Result<Self, AsymptoticSeriesError> {
        self.linear_combination(rhs, true)
    }

    /// Multiplies two series. A pole decreases the other factor's precision.
    ///
    /// # Errors
    /// Returns an error for mismatched variables, exponent overflow, or an oversized result.
    pub fn mul(&self, rhs: &Self) -> Result<Self, AsymptoticSeriesError> {
        self.require_same_variable(rhs)?;
        let Some((lhs_value, rhs_value)) = self.valuation_bound().zip(rhs.valuation_bound()) else {
            return Ok(Self::empty(self.variable.clone(), None));
        };
        let cutoff = self
            .cutoff()
            .map(|order| order + rhs_value)
            .into_iter()
            .chain(rhs.cutoff().map(|order| order + lhs_value))
            .min();
        let mut result = self.with_cutoff(cutoff)?;
        for (&lhs_power, lhs_coefficient) in &self.terms {
            for (&rhs_power, rhs_coefficient) in &rhs.terms {
                let power = i64::from(lhs_power) + i64::from(rhs_power);
                if cutoff.is_some_and(|order| power >= order) {
                    break;
                }
                accumulate(
                    &mut result.terms,
                    exponent(power)?,
                    lhs_coefficient * rhs_coefficient,
                );
                ensure_formal_size(result.terms.len())?;
            }
        }
        Ok(result)
    }

    /// Divides by a series with a known leading term. An exact quotient stays
    /// exact; a nonterminating quotient needs precision from at least one input.
    /// Use [`Self::truncate`] to supply that precision when both inputs are exact.
    ///
    /// # Errors
    /// Returns an error for mismatched variables, a divisor without a known leading
    /// term, an infinite exact quotient, or a result exceeding arithmetic limits.
    pub fn div(&self, rhs: &Self) -> Result<Self, AsymptoticSeriesError> {
        self.require_same_variable(rhs)?;
        let (&leading_power, leading) = rhs
            .terms
            .first_key_value()
            .ok_or(AsymptoticSeriesError::NonInvertibleDivisor)?;
        let Some(lhs_value) = self.valuation_bound() else {
            return Ok(Self::empty(self.variable.clone(), None));
        };
        let rhs_value = i64::from(leading_power);
        let cutoff = self
            .cutoff()
            .map(|order| order - rhs_value)
            .into_iter()
            .chain(rhs.cutoff().map(|order| order + lhs_value - 2 * rhs_value))
            .min();
        let mut result = self.with_cutoff(cutoff)?;
        let degree = |series: &Self| {
            i64::from(
                *series
                    .terms
                    .keys()
                    .next_back()
                    .expect("nonzero Laurent polynomial"),
            )
        };
        let ceiling = cutoff.unwrap_or_else(|| degree(self) - degree(rhs) + 1);
        let mut pending = BTreeMap::from_iter(
            self.terms
                .iter()
                .map(|(&power, coefficient)| (i64::from(power), coefficient.clone())),
        );
        while let Some((power, coefficient)) = pending.pop_first() {
            let quotient_power = power - rhs_value;
            if quotient_power >= ceiling {
                if cutoff.is_none() {
                    return Err(AsymptoticSeriesError::InfiniteQuotient);
                }
                break;
            }
            ensure_formal_size(result.terms.len() + 1)?;
            let quotient = coefficient / leading;
            for (&rhs_power, rhs_coefficient) in rhs.terms.iter().skip(1) {
                let product_power = quotient_power + i64::from(rhs_power);
                if cutoff.is_some_and(|order| product_power >= order + rhs_value) {
                    break;
                }
                accumulate(&mut pending, product_power, -(&quotient * rhs_coefficient));
                ensure_formal_size(pending.len())?;
            }
            result.terms.insert(exponent(quotient_power)?, quotient);
        }
        Ok(result)
    }

    /// Raises the series to a signed integer power. Power zero is exact one.
    ///
    /// # Errors
    /// Returns an error if the power exceeds the work limit, an inverse cannot
    /// be represented, or an intermediate result exceeds arithmetic limits.
    pub fn pow(&self, power: i32) -> Result<Self, AsymptoticSeriesError> {
        let mut remaining = power.unsigned_abs();
        if remaining > MAX_TAYLOR_SERIES_POWER_EXPONENT {
            return Err(AsymptoticSeriesError::WorkLimit);
        }
        let mut result = Self::one(self.variable.clone());
        let mut base = self.clone();
        while remaining != 0 {
            if remaining & 1 != 0 {
                result = result.mul(&base)?;
            }
            remaining >>= 1;
            if remaining != 0 {
                base = base.mul(&base)?;
            }
        }
        if power < 0 {
            Self::one(self.variable.clone()).div(&result)
        } else {
            Ok(result)
        }
    }

    /// Substitutes `inner` for the outer variable; the result uses `inner`'s variable.
    /// Composition around zero requires a positive inner valuation. Exact zero is
    /// allowed if the outer series has no pole and its constant coefficient is known.
    ///
    /// # Errors
    /// Returns an error for an invalid inner valuation or an undefined or unrepresentable
    /// substitution, including a pole substituted into a series without a known leading term.
    pub fn compose(&self, inner: &Self) -> Result<Self, AsymptoticSeriesError> {
        let Some(value) = inner.valuation_bound() else {
            if self.valuation_bound().is_some_and(|power| power < 0) {
                return Err(AsymptoticSeriesError::InvalidComposition);
            }
            let coefficient = self
                .coefficient(0)
                .ok_or(AsymptoticSeriesError::InvalidComposition)?;
            return Self::new(inner.variable.clone(), [(0, coefficient)], None);
        };
        if value <= 0 {
            return Err(AsymptoticSeriesError::InvalidComposition);
        }
        if inner.terms.is_empty() && self.valuation_bound().is_some_and(|power| power < 0) {
            return Err(AsymptoticSeriesError::NonInvertibleDivisor);
        }
        let outer_cutoff = self.cutoff().map(|order| order * value);
        let inner_cutoff = inner.cutoff().and_then(|order| {
            let &power = self.terms.keys().find(|&&power| power != 0)?;
            Some(order + (i64::from(power) - 1) * value)
        });
        let cutoff = outer_cutoff.into_iter().chain(inner_cutoff).min();
        let mut result = inner.with_cutoff(cutoff)?;
        for (&power, coefficient) in &self.terms {
            if cutoff.is_some_and(|order| i64::from(power) * value >= order) {
                break;
            }
            let mut substituted = if power != 0
                && let Some(order) = cutoff
            {
                let needed = order - (i64::from(power) - 1) * value;
                inner.truncate(BigO(exponent(needed)?)).pow(power)?
            } else {
                inner.pow(power)?
            };
            for value in substituted.terms.values_mut() {
                *value *= coefficient;
            }
            result = result.add(&substituted)?;
        }
        Ok(result)
    }

    /// Differentiates termwise. An `O(1)` tail keeps order zero because constants vanish.
    ///
    /// # Errors
    /// Returns an error if an exponent or cutoff underflows.
    pub fn differentiate(&self) -> Result<Self, AsymptoticSeriesError> {
        let mut result = self.with_cutoff(
            self.cutoff()
                .map(|order| if order == 0 { 0 } else { order - 1 }),
        )?;
        for (&power, coefficient) in &self.terms {
            if power != 0 {
                let shifted = exponent(i64::from(power) - 1)?;
                result
                    .terms
                    .insert(shifted, coefficient * BigInt::from(power));
            }
        }
        Ok(result)
    }

    /// Integrates termwise with zero constant of integration.
    ///
    /// # Errors
    /// Returns an error if an exponent or cutoff overflows, or if a nonzero
    /// coefficient of `x^-1` is known or possible (it would require a logarithm).
    pub fn integrate(&self) -> Result<Self, AsymptoticSeriesError> {
        if self.terms.contains_key(&-1) || self.cutoff().is_some_and(|order| order <= -1) {
            return Err(AsymptoticSeriesError::LogarithmicIntegral);
        }
        let mut result = self.with_cutoff(self.cutoff().map(|order| order + 1))?;
        for (&power, coefficient) in &self.terms {
            let shifted = exponent(i64::from(power) + 1)?;
            result
                .terms
                .insert(shifted, coefficient / BigInt::from(shifted));
        }
        Ok(result)
    }

    /// Reduces precision to `cutoff`, dropping terms at or above it.
    #[must_use]
    pub fn truncate(&self, cutoff: BigO) -> Self {
        let cutoff = self
            .remainder
            .map_or(cutoff, |prior| BigO(prior.0.min(cutoff.0)));
        Self {
            variable: self.variable.clone(),
            remainder: Some(cutoff),
            terms: self
                .terms
                .iter()
                .take_while(|&(&power, _)| power < cutoff.0)
                .map(|(&power, coefficient)| (power, coefficient.clone()))
                .collect(),
        }
    }

    /// Explicitly discards the unknown tail, leaving an exact Laurent polynomial.
    #[must_use]
    pub fn remove_o(&self) -> Self {
        Self {
            remainder: None,
            ..self.clone()
        }
    }

    /// Encodes the retained terms and, if present, an unevaluated `O(x^n)` head.
    pub fn to_expr(&self) -> Expr {
        let variable = Expr::symbol(self.variable.name());
        let monomial = |power| {
            if power == 0 {
                Expr::integer(1)
            } else {
                Expr::pow(variable.clone(), power).expect("signed power of a symbolic variable")
            }
        };
        Expr::add(
            self.terms
                .iter()
                .map(|(&power, coefficient)| {
                    Expr::mul([
                        Expr::from_normalized_rational(coefficient.clone()),
                        monomial(power),
                    ])
                })
                .chain(
                    self.remainder
                        .map(|order| Expr::apply("O", [monomial(order.0)])),
                ),
        )
    }

    fn empty(variable: Symbol, remainder: Option<BigO>) -> Self {
        Self {
            variable,
            terms: BTreeMap::new(),
            remainder,
        }
    }

    fn one(variable: Symbol) -> Self {
        let mut result = Self::empty(variable, None);
        result.terms.insert(0, BigRational::one());
        result
    }

    fn with_cutoff(&self, order: Option<i64>) -> Result<Self, AsymptoticSeriesError> {
        Ok(Self::empty(
            self.variable.clone(),
            order.map(exponent).transpose()?.map(BigO),
        ))
    }

    fn cutoff(&self) -> Option<i64> {
        self.remainder.map(|order| i64::from(order.0))
    }

    fn valuation_bound(&self) -> Option<i64> {
        self.terms
            .first_key_value()
            .map(|(&power, _)| i64::from(power))
            .or_else(|| self.cutoff())
    }

    fn require_same_variable(&self, rhs: &Self) -> Result<(), AsymptoticSeriesError> {
        (self.variable == rhs.variable)
            .then_some(())
            .ok_or(AsymptoticSeriesError::DifferentVariables)
    }

    fn linear_combination(
        &self,
        rhs: &Self,
        subtract: bool,
    ) -> Result<Self, AsymptoticSeriesError> {
        self.require_same_variable(rhs)?;
        let cutoff = self.cutoff().into_iter().chain(rhs.cutoff()).min();
        let mut result = self.with_cutoff(cutoff)?;
        for (input, negate) in [(self, false), (rhs, subtract)] {
            for (&power, coefficient) in &input.terms {
                if cutoff.is_some_and(|order| i64::from(power) >= order) {
                    break;
                }
                accumulate(
                    &mut result.terms,
                    power,
                    if negate {
                        -coefficient
                    } else {
                        coefficient.clone()
                    },
                );
            }
        }
        ensure_formal_size(result.terms.len())?;
        Ok(result)
    }
}

fn check_taylor_budget(variables: usize, order: usize) -> Result<(), MultivariateTaylorError> {
    if order > MAX_TOTAL_ORDER || variables > MAX_TAYLOR_VARIABLES {
        return Err(MultivariateTaylorError::WorkLimit);
    }
    let mut terms = 1;
    for degree in 1..=order {
        terms = terms * (variables + degree) / degree;
        if terms > MAX_TAYLOR_TERMS {
            return Err(MultivariateTaylorError::WorkLimit);
        }
    }
    Ok(())
}

fn check_taylor_size(expression: &Expr) -> Result<(), MultivariateTaylorError> {
    (expression.node_count() <= MAX_TAYLOR_NODES)
        .then_some(())
        .ok_or(MultivariateTaylorError::WorkLimit)
}

pub(super) fn certify_univariate_analytic_at_zero(
    expression: &Expr,
    variable: &Symbol,
) -> Result<BTreeSet<DomainCondition>, MultivariateTaylorError> {
    check_taylor_size(expression)?;
    let centers = BTreeMap::from([(variable.clone(), Expr::integer(0))]);
    let mut conditions = BTreeSet::new();
    certify_center(expression, &centers, &mut conditions)?;
    Ok(conditions)
}

pub(super) fn evaluate_univariate_at_zero(
    expression: &Expr,
    variable: &Symbol,
) -> Result<Expr, MultivariateTaylorError> {
    let centers = BTreeMap::from([(variable.clone(), Expr::integer(0))]);
    centered_value(expression, &centers, &mut HashMap::new())
}

pub(super) fn simplify_centered_constant(expression: &Expr) -> Expr {
    if expression.as_rational().is_some() {
        return expression.clone();
    }
    let mut current = combine_fractional_powers(expression, None);
    if current.as_rational().is_some() {
        return current;
    }
    if current.node_count() <= 256 {
        let rationalized = radsimp(&current);
        if rationalized != current {
            let recombined = combine_fractional_powers(&rationalized, None);
            if recombined.as_rational().is_some() || recombined.node_count() <= current.node_count()
            {
                current = recombined;
            }
        }
    }
    if current.as_rational().is_none()
        && current.node_count() <= 128
        && let Ok(expanded) = current.expand()
        && expanded != current
        && expanded.node_count() <= 512
    {
        let recombined = combine_fractional_powers(&expanded, None);
        if recombined.as_rational().is_some() || recombined.node_count() < current.node_count() {
            current = recombined;
        }
    }
    current
}

pub(super) fn certified_constant_sign(value: &Expr) -> Option<Ordering> {
    // Strip conditions so uncertified guards cannot circularly prove themselves.
    let plain = value.without_conditions();
    if let Some(rational) = plain.as_rational() {
        return Some(rational.cmp(&BigRational::zero()));
    }
    if is_exact_positive(&plain) == PredicateDecision::True {
        return Some(Ordering::Greater);
    }
    if is_exact_negative(&plain) == PredicateDecision::True {
        return Some(Ordering::Less);
    }
    if exact_equal(&plain, &Expr::integer(0)) == PredicateDecision::True {
        return Some(Ordering::Equal);
    }
    if plain.free_symbols_iter().next().is_none() {
        for bits in [64u32, 128u32] {
            if let Ok(precision) = BinaryPrecision::new(bits)
                && let Ok(ball) = enclose_expr(&plain, precision)
            {
                if ball.is_strictly_positive() {
                    return Some(Ordering::Greater);
                }
                if ball.is_strictly_negative() {
                    return Some(Ordering::Less);
                }
            }
        }
    }
    None
}

pub(super) fn collapse_integer_powers_of_rational_powers(expression: &Expr) -> Expr {
    fn rewrite(node: &Expr, memo: &mut HashMap<Expr, Expr>) -> Expr {
        if let Some(cached) = memo.get(node) {
            return cached.clone();
        }
        let rebuilt = match node.view() {
            ExprView::Rational(_) | ExprView::Symbol(_) => node.clone(),
            ExprView::Add(terms) => Expr::add(terms.iter().map(|term| rewrite(term, memo)))
                .with_conditions(node.domain_conditions().iter().cloned()),
            ExprView::Mul(factors) => Expr::mul(factors.iter().map(|factor| rewrite(factor, memo)))
                .with_conditions(node.domain_conditions().iter().cloned()),
            ExprView::Pow { base, exponent } => {
                let rewritten_base = rewrite(base, memo);
                if let ExprView::RationalPow {
                    base: inner_base,
                    exponent: inner_exponent,
                } = rewritten_base.view()
                {
                    let combined = inner_exponent * BigRational::from_integer(exponent.clone());
                    Expr::pow_rational(inner_base.clone(), combined)
                        .map(|powered| {
                            powered.with_conditions(node.domain_conditions().iter().cloned())
                        })
                        .unwrap_or_else(|_| node.clone())
                } else if rewritten_base != *base {
                    Expr::pow(rewritten_base, exponent.clone())
                        .map(|powered| {
                            powered.with_conditions(node.domain_conditions().iter().cloned())
                        })
                        .unwrap_or_else(|_| node.clone())
                } else {
                    node.clone()
                }
            }
            ExprView::RationalPow { base, exponent } => {
                let rewritten_base = rewrite(base, memo);
                if rewritten_base != *base {
                    Expr::pow_rational(rewritten_base, exponent.clone())
                        .map(|powered| {
                            powered.with_conditions(node.domain_conditions().iter().cloned())
                        })
                        .unwrap_or_else(|_| node.clone())
                } else {
                    node.clone()
                }
            }
            ExprView::Function { function, args } => {
                let rewritten_args: Vec<_> = args.iter().map(|arg| rewrite(arg, memo)).collect();
                if rewritten_args.iter().zip(args.iter()).any(|(a, b)| a != b) {
                    Expr::apply(function.name(), rewritten_args)
                        .with_conditions(node.domain_conditions().iter().cloned())
                } else {
                    node.clone()
                }
            }
        };
        memo.insert(node.clone(), rebuilt.clone());
        rebuilt
    }
    rewrite(expression, &mut HashMap::new())
}

fn certify_center(
    expression: &Expr,
    centers: &BTreeMap<Symbol, Expr>,
    conditions: &mut BTreeSet<DomainCondition>,
) -> Result<Expr, MultivariateTaylorError> {
    let mut memo = HashMap::new();
    let value = centered_value(expression, centers, &mut memo)?;
    let mut obligations = BTreeSet::new();
    expression.visit_unique(|node| {
        obligations.extend(node.domain_conditions().iter().cloned());
        if let ExprView::Function { function, args } = node.view() {
            match (function.name(), args) {
                ("log" | "Log", [argument]) => {
                    obligations.insert(DomainCondition::predicate(
                        REAL_POSITIVE_DOMAIN_PREDICATE,
                        [argument.clone()],
                    ));
                }
                ("real_power", [base, exponent]) => {
                    obligations.insert(DomainCondition::predicate(
                        REAL_POWER_DOMAIN_PREDICATE,
                        [base.clone(), exponent.clone()],
                    ));
                }
                _ => {}
            }
        }
    });
    for condition in obligations {
        let certified = match &condition {
            DomainCondition::NonZero(operand) => {
                let value = centered_value(operand, centers, &mut memo)?;
                is_strictly_nonzero(&value)
                    || (is_parameter_only(operand, centers) && !is_known_zero(&value))
            }
            DomainCondition::Predicate { name, args }
                if name.as_ref() == REAL_POSITIVE_DOMAIN_PREDICATE && args.len() == 1 =>
            {
                is_strictly_positive(&centered_value(&args[0], centers, &mut memo)?)
            }
            DomainCondition::Predicate { name, args }
                if name.as_ref() == REAL_GAMMA_DOMAIN_PREDICATE && args.len() == 1 =>
            {
                let value = centered_value(&args[0], centers, &mut memo)?;
                value.as_rational().is_some() && {
                    digamma(&value)?;
                    true
                }
            }
            DomainCondition::Predicate { name, args }
                if name.as_ref() == RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE
                    && args.len() == 1 =>
            {
                is_strictly_positive(&centered_value(&args[0], centers, &mut memo)?)
            }
            DomainCondition::Predicate { name, args }
                if name.as_ref() == REAL_RATIONAL_POWER_DOMAIN_PREDICATE && args.len() == 2 =>
            {
                let base = centered_value(&args[0], centers, &mut memo)?;
                let exponent = centered_value(&args[1], centers, &mut memo)?;
                exponent.as_rational().is_some_and(|power| {
                    is_certified_rational_power_base(&base, power)
                        && Expr::pow_rational(base.clone(), power.clone()).is_ok()
                })
            }
            DomainCondition::Predicate { name, args }
                if name.as_ref() == REAL_POWER_DOMAIN_PREDICATE && args.len() == 2 =>
            {
                let base = centered_value(&args[0], centers, &mut memo)?;
                centered_value(&args[1], centers, &mut memo)?;
                is_strictly_positive(&base)
            }
            DomainCondition::Predicate { name, args } => match (name.as_ref(), args.as_ref()) {
                (REAL_ARCSINH_DOMAIN_PREDICATE | REAL_ERF_DOMAIN_PREDICATE, [argument]) => {
                    centered_value(argument, centers, &mut memo)?;
                    true
                }
                (
                    REAL_CLOSED_UNIT_INTERVAL_DOMAIN_PREDICATE
                    | REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE,
                    [argument],
                ) => is_in_open_unit_interval(&centered_value(argument, centers, &mut memo)?),
                _ => false,
            },
        };
        if !certified {
            return Err(MultivariateTaylorError::UncertifiedDomain);
        }
        if condition_is_parameter_only(&condition, centers) {
            conditions.insert(condition);
        }
    }
    Ok(value)
}

fn collect_taylor_terms(
    mut derivative: Expr,
    shifts: &[(Symbol, Expr)],
    remaining: usize,
    centers: &BTreeMap<Symbol, Expr>,
    monomial: &Expr,
    terms: &mut Vec<Expr>,
) -> Result<(), MultivariateTaylorError> {
    if derivative.as_rational().is_some_and(Zero::is_zero) {
        return Ok(());
    }
    check_taylor_size(&derivative)?;
    if remaining == 0 || shifts.is_empty() {
        let coefficient = centered_value(&derivative, centers, &mut HashMap::new())?;
        if !is_known_zero(&coefficient) {
            terms.push(Expr::mul([coefficient, monomial.clone()]));
        }
        return Ok(());
    }
    let ((variable, shift), rest) = shifts.split_first().expect("nonempty shifts");
    let mut factorial = BigInt::one();
    for degree in 0..=remaining {
        let term = if degree == 0 {
            monomial.clone()
        } else {
            let next = differentiate(&derivative, variable)?;
            derivative = collapse_integer_powers_of_rational_powers(&next);
            if derivative.as_rational().is_some_and(Zero::is_zero) {
                break;
            }
            factorial *= degree;
            Expr::mul([
                monomial.clone(),
                Expr::pow(shift.clone(), degree).expect("positive Taylor monomial degree"),
                Expr::from_normalized_rational(BigRational::new(BigInt::one(), factorial.clone())),
            ])
        };
        collect_taylor_terms(
            derivative.clone(),
            rest,
            remaining - degree,
            centers,
            &term,
            terms,
        )?;
    }
    Ok(())
}

fn centered_value(
    expression: &Expr,
    centers: &BTreeMap<Symbol, Expr>,
    memo: &mut HashMap<Expr, Expr>,
) -> Result<Expr, MultivariateTaylorError> {
    if let Some(value) = memo.get(expression) {
        return Ok(value.clone());
    }
    let value = match expression.view() {
        ExprView::Rational(value) => Expr::from_normalized_rational(value.clone()),
        ExprView::Symbol(symbol) => centers
            .get(symbol)
            .cloned()
            .unwrap_or_else(|| Expr::symbol(symbol.name())),
        ExprView::Add(children) | ExprView::Mul(children) => {
            let evaluated = children
                .iter()
                .map(|child| centered_value(child, centers, memo))
                .collect::<Result<Vec<_>, _>>()?;
            let combined = match expression.view() {
                ExprView::Add(_) => Expr::add(evaluated),
                _ => Expr::mul(evaluated),
            };
            if combined.as_rational().is_none() && contains_rational_power(&combined) {
                simplify_centered_constant(&combined)
            } else {
                combined
            }
        }
        ExprView::Pow { base, exponent } => {
            if exponent.abs() > BigInt::from(MAX_TAYLOR_SERIES_POWER_EXPONENT) {
                return Err(MultivariateTaylorError::WorkLimit);
            }
            let fixed_parameter_base = is_parameter_only(base, centers);
            let base = centered_value(base, centers, memo)?;
            if !exponent.is_positive()
                && !(is_strictly_nonzero(&base) || (fixed_parameter_base && !is_known_zero(&base)))
            {
                return Err(MultivariateTaylorError::UncertifiedDomain);
            }
            if let ExprView::RationalPow {
                base: inner_base,
                exponent: inner_exponent,
            } = base.view()
                && is_strictly_nonzero(&base)
            {
                let combined = inner_exponent * BigRational::from_integer(exponent.clone());
                Expr::pow_rational(inner_base.clone(), combined)?
            } else {
                Expr::pow(base, exponent.clone())?
            }
        }
        ExprView::RationalPow { base, exponent } => {
            centered_rational_power(centered_value(base, centers, memo)?, exponent.clone())?
        }
        ExprView::Function { function, args } => {
            let name = function.name();
            match (ExactConstant::from_name(name), args) {
                (Some(constant @ (ExactConstant::EulerNumber | ExactConstant::Pi)), []) => {
                    Expr::exact_constant(constant)
                }
                (_, [argument]) => {
                    centered_function(name, centered_value(argument, centers, memo)?)?
                }
                (_, [base, exponent]) if name == "real_power" => {
                    let base = centered_value(base, centers, memo)?;
                    let exponent = centered_value(exponent, centers, memo)?;
                    if !is_strictly_positive(&base) {
                        return Err(MultivariateTaylorError::UncertifiedDomain);
                    }
                    if let Some(power) = exponent.as_rational() {
                        centered_rational_power(base, power.clone())?
                    } else {
                        Expr::apply("real_power", [base, exponent])
                    }
                }
                (_, [order, argument]) if name == "PolyGamma" => {
                    let order = centered_value(order, centers, memo)?;
                    let order = order
                        .as_rational()
                        .filter(|value| value.is_integer())
                        .and_then(|value| value.to_integer().to_i32())
                        .ok_or(PolyGammaError::InvalidOrder)?;
                    polygamma(order, centered_value(argument, centers, memo)?)?
                }
                _ => return Err(MultivariateTaylorError::UnsupportedExpression(name.into())),
            }
        }
    };
    memo.insert(expression.clone(), value.clone());
    Ok(value)
}

fn contains_rational_power(expression: &Expr) -> bool {
    expression
        .subexprs()
        .any(|node| matches!(node.view(), ExprView::RationalPow { .. }))
}

fn is_strictly_positive(value: &Expr) -> bool {
    certified_constant_sign(value) == Some(Ordering::Greater)
}

fn is_strictly_negative(value: &Expr) -> bool {
    certified_constant_sign(value) == Some(Ordering::Less)
}

fn is_strictly_nonzero(value: &Expr) -> bool {
    matches!(
        certified_constant_sign(value),
        Some(Ordering::Greater | Ordering::Less)
    )
}

fn is_known_zero(value: &Expr) -> bool {
    certified_constant_sign(value) == Some(Ordering::Equal)
}

fn is_certified_rational_power_base(base: &Expr, exponent: &BigRational) -> bool {
    is_strictly_positive(base)
        || (is_strictly_negative(base) && !(exponent.denom() % BigInt::from(2u8)).is_zero())
}

fn is_parameter_only(expression: &Expr, centers: &BTreeMap<Symbol, Expr>) -> bool {
    !expression
        .free_symbols_iter()
        .any(|symbol| centers.contains_key(symbol))
}

fn condition_is_parameter_only(
    condition: &DomainCondition,
    centers: &BTreeMap<Symbol, Expr>,
) -> bool {
    match condition {
        DomainCondition::NonZero(operand) => is_parameter_only(operand, centers),
        DomainCondition::Predicate { args, .. } => {
            args.iter().all(|arg| is_parameter_only(arg, centers))
        }
    }
}

fn centered_rational_power(
    base: Expr,
    exponent: BigRational,
) -> Result<Expr, MultivariateTaylorError> {
    if !is_certified_rational_power_base(&base, &exponent) {
        return Err(MultivariateTaylorError::UncertifiedDomain);
    }
    let power = if let ExprView::RationalPow {
        base: inner_base,
        exponent: inner_exponent,
    } = base.view()
        && is_strictly_positive(inner_base)
    {
        Expr::pow_rational(inner_base.clone(), inner_exponent * exponent)?
    } else {
        Expr::pow_rational(base, exponent)?
    };
    Ok(if power.free_symbols_iter().next().is_none() {
        power.without_conditions()
    } else {
        power
    })
}

fn is_in_open_unit_interval(value: &Expr) -> bool {
    let plain = value.without_conditions();
    if let Some(rational) = plain.as_rational() {
        return rational.abs() < BigRational::one();
    }
    if plain.free_symbols_iter().next().is_none() {
        let one = BigRational::one();
        let neg_one = -one.clone();
        for bits in [64u32, 128u32] {
            if let Ok(precision) = BinaryPrecision::new(bits)
                && let Ok(ball) = enclose_expr(&plain, precision)
                && ball.lower() > neg_one
                && ball.upper() < one
            {
                return true;
            }
        }
    }
    false
}

fn centered_function(name: &str, argument: Expr) -> Result<Expr, MultivariateTaylorError> {
    let rational = argument.as_rational();
    let (canonical, identity) = match name {
        "sqrt" | "Sqrt" => {
            return centered_rational_power(argument, BigRational::new(1.into(), 2.into()));
        }
        "trigamma" if rational.is_some() => return Ok(polygamma(1, argument)?),
        "erf" => return Ok(erf(argument)),
        "ArcCos" if rational.is_some_and(Zero::is_zero) => {
            return Ok(Expr::rational(1, 2)? * Expr::exact_constant(ExactConstant::Pi));
        }
        "ArcSin" | "ArcCos" | "ArcTanh" if is_in_open_unit_interval(&argument) => {
            (name, rational.is_some_and(Zero::is_zero).then_some(0))
        }
        "ArcSin" | "ArcCos" | "ArcTanh" => {
            return Err(MultivariateTaylorError::UncertifiedDomain);
        }
        "gamma" if rational.is_some() => return Ok(gamma(&argument)?),
        "digamma" if rational.is_some() => return Ok(digamma(&argument)?),
        "log_abs" if is_strictly_nonzero(&argument) => (
            "log_abs",
            rational
                .is_some_and(|value| value.abs().is_one())
                .then_some(0),
        ),
        "log_abs" => return Err(MultivariateTaylorError::UncertifiedDomain),
        "sinh" | "tan" | "tanh" | "ArcTan" | "ArcSinh" if rational.is_some_and(Zero::is_zero) => {
            (name, Some(0))
        }
        "cosh" | "sec" | "sech" if rational.is_some_and(Zero::is_zero) => (name, Some(1)),
        "sinh" | "cosh" | "tanh" | "ArcTan" | "ArcSinh" => (name, None),
        "exp" | "Exp" => ("exp", rational.is_some_and(Zero::is_zero).then_some(1)),
        "sin" | "Sin" => ("sin", rational.is_some_and(Zero::is_zero).then_some(0)),
        "cos" | "Cos" => ("cos", rational.is_some_and(Zero::is_zero).then_some(1)),
        "log" | "Log" if is_strictly_positive(&argument) => {
            ("log", rational.is_some_and(One::is_one).then_some(0))
        }
        "log" | "Log" => return Err(MultivariateTaylorError::UncertifiedDomain),
        _ => return Err(MultivariateTaylorError::UnsupportedExpression(name.into())),
    };
    Ok(identity.map_or_else(|| Expr::apply(canonical, [argument]), Expr::integer))
}

fn exponent(power: i64) -> Result<i32, AsymptoticSeriesError> {
    i32::try_from(power).map_err(|_| AsymptoticSeriesError::ExponentOverflow)
}

fn accumulate<K: Ord + Copy>(
    terms: &mut BTreeMap<K, BigRational>,
    power: K,
    coefficient: BigRational,
) {
    let value = terms.entry(power).or_default();
    *value += coefficient;
    if value.is_zero() {
        terms.remove(&power);
    }
}

fn ensure_formal_size(size: usize) -> Result<(), AsymptoticSeriesError> {
    (size <= MAX_FORMAL_TERMS)
        .then_some(())
        .ok_or(AsymptoticSeriesError::WorkLimit)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn taylor_rejects_gamma_family_poles_before_constructing_coefficients() {
        let x = Expr::symbol("x");
        let variable = Symbol::new("x");
        for source in [
            gamma(&x).unwrap(),
            Expr::apply("gamma", [x.clone()]),
            digamma(&x).unwrap(),
            Expr::integer(0)
                .with_conditions(gamma(&x).unwrap().domain_conditions().iter().cloned()),
        ] {
            for point in [0, -2] {
                assert!(matches!(
                    multivariate_taylor(&source, &[(variable.clone(), Expr::integer(point))], 1),
                    Err(MultivariateTaylorError::Gamma(GammaError::Pole { .. }))
                ));
            }
        }
    }

    #[test]
    fn multivariate_square_root_uses_its_analytic_branch() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let z = &x + &y;
        let half = BigRational::new(1.into(), 2.into());
        let source = Expr::pow_rational(Expr::integer(1) + &z, half.clone()).unwrap();
        let point = [
            (Symbol::new("x"), Expr::integer(0)),
            (Symbol::new("y"), Expr::integer(0)),
        ];
        let actual = multivariate_taylor(&source, &point, 2).unwrap().to_expr();
        let expected = Expr::add([
            Expr::integer(1),
            Expr::mul([Expr::from_normalized_rational(half), z.clone()]),
            Expr::mul([
                Expr::from_rational(BigRational::new((-1).into(), 8.into())).unwrap(),
                Expr::pow(z, 2).unwrap(),
            ]),
        ]);
        assert_eq!(
            actual.expand().unwrap().without_conditions(),
            expected.expand().unwrap().without_conditions()
        );
    }

    #[test]
    fn gamma_taylor_at_one_matches_polygamma_coefficients() {
        let t = Expr::symbol("t");
        let source = gamma(&(Expr::integer(1) + &t)).unwrap();
        let point = [(Symbol::new("t"), Expr::integer(0))];
        let actual = multivariate_taylor(&source, &point, 3).unwrap().to_expr();
        let d = digamma(&Expr::integer(1)).unwrap();
        let p = polygamma(1, Expr::integer(1)).unwrap();
        let q = polygamma(2, Expr::integer(1)).unwrap();
        let linear = &d * &t;
        let quadratic = Expr::from_normalized_rational(BigRational::new(1.into(), 2.into()))
            * (&Expr::pow(d.clone(), 2).unwrap() + &p)
            * Expr::pow(t.clone(), 2).unwrap();
        let cubic = Expr::from_normalized_rational(BigRational::new(1.into(), 6.into()))
            * Expr::add([
                Expr::pow(d.clone(), 3).unwrap(),
                Expr::mul([Expr::integer(3), d, p]),
                q,
            ])
            * Expr::pow(t, 3).unwrap();
        let expected = Expr::add([Expr::integer(1), linear, quadratic, cubic]);
        assert_eq!(
            actual.expand().unwrap().without_conditions(),
            expected.expand().unwrap().without_conditions()
        );
    }

    #[test]
    fn parameterized_radical_series_preserves_the_fixed_denominator_guard() {
        let x = Expr::symbol("x");
        let d = Expr::symbol("d");
        let square = Expr::pow(x.clone(), 2).unwrap();
        let inv_d_sq = Expr::pow(d.clone(), -2).unwrap();
        let root = Expr::pow_rational(
            Expr::integer(1) - &square * &inv_d_sq,
            BigRational::new(1.into(), 2.into()),
        )
        .unwrap();
        let source = Expr::pow(d.clone(), 2).unwrap() * (Expr::integer(1) - root);
        let series = multivariate_taylor(&source, &[(Symbol::new("x"), Expr::integer(0))], 8)
            .unwrap()
            .to_expr();
        let expected = Expr::rational(1, 2).unwrap() * square
            + Expr::rational(1, 8).unwrap() * Expr::pow(x.clone(), 4).unwrap() * inv_d_sq
            + Expr::rational(1, 16).unwrap()
                * Expr::pow(x.clone(), 6).unwrap()
                * Expr::pow(d.clone(), -4).unwrap()
            + Expr::rational(5, 128).unwrap()
                * Expr::pow(x, 8).unwrap()
                * Expr::pow(d.clone(), -6).unwrap();
        let convert = crate::RationalFunction::from_expr_algebraic;
        assert_eq!(convert(&series).unwrap(), convert(&expected).unwrap());
        assert!(
            series
                .domain_conditions()
                .contains(&DomainCondition::NonZero(d))
        );
    }

    #[test]
    fn taylor_rejects_logarithm_of_zero() {
        let expression = Expr::apply("log_abs", [Expr::symbol("x")]);
        assert_eq!(
            multivariate_taylor(&expression, &[(Symbol::new("x"), Expr::integer(0))], 0),
            Err(MultivariateTaylorError::UncertifiedDomain)
        );
    }

    fn spike_fa_expression(a: &Expr) -> Expr {
        let half = BigRational::new(1.into(), 2.into());
        let three_halves = BigRational::new(3.into(), 2.into());
        let sqrt3 = Expr::pow_rational(Expr::integer(3), half).unwrap();
        let quadratic = Expr::add([
            Expr::integer(1),
            a.clone(),
            Expr::pow(a.clone(), 2).unwrap(),
        ]);
        let denom_root = Expr::pow_rational(quadratic, three_halves).unwrap();
        Expr::mul([
            Expr::rational(3, 2).unwrap(),
            sqrt3,
            a.clone(),
            Expr::add([Expr::integer(1), a.clone()]),
            Expr::pow(denom_root, -1).unwrap(),
        ])
    }

    #[test]
    fn taylor_certifies_positive_quadratic_radical_interior_domain() {
        let a = Expr::symbol("a");
        let eps = Expr::symbol("eps");
        let fa = spike_fa_expression(&a);
        let shifted = crate::substitute(
            &fa,
            &HashMap::from([(a, Expr::add([Expr::integer(1), -eps.clone()]))]),
        )
        .unwrap();
        let expr = Expr::add([Expr::integer(1), -shifted]);
        let series = multivariate_taylor(&expr, &[(Symbol::new("eps"), Expr::integer(0))], 4)
            .expect("strictly positive quadratic radicand should certify at eps = 0")
            .to_expr();
        let expected = Expr::add([
            Expr::rational(3, 8).unwrap() * Expr::pow(eps.clone(), 2).unwrap(),
            Expr::rational(3, 8).unwrap() * Expr::pow(eps.clone(), 3).unwrap(),
            Expr::rational(91, 384).unwrap() * Expr::pow(eps, 4).unwrap(),
        ]);
        assert_eq!(
            series.expand().unwrap().without_conditions(),
            expected.expand().unwrap().without_conditions()
        );
        assert!(series.domain_conditions().is_empty());
        let order6 = multivariate_taylor(&expr, &[(Symbol::new("eps"), Expr::integer(0))], 6)
            .expect("higher-order expansion of fa should stay compact and certified")
            .to_expr();
        assert!(order6.domain_conditions().is_empty());
    }

    #[test]
    fn taylor_certifies_algebraic_radical_and_log_interior_centers() {
        let eps = Expr::symbol("eps");
        let sqrt3 =
            Expr::pow_rational(Expr::integer(3), BigRational::new(1.into(), 2.into())).unwrap();
        let nested_root = Expr::pow_rational(
            Expr::add([sqrt3.clone(), eps.clone()]),
            BigRational::new(1.into(), 2.into()),
        )
        .unwrap();
        let series =
            multivariate_taylor(&nested_root, &[(Symbol::new("eps"), Expr::integer(0))], 2)
                .expect("sqrt(sqrt(3) + eps) should certify in the interior")
                .to_expr();
        assert!(series.domain_conditions().is_empty());

        let log_radical = Expr::apply("log", [Expr::add([sqrt3.clone(), eps.clone()])]);
        let log_series =
            multivariate_taylor(&log_radical, &[(Symbol::new("eps"), Expr::integer(0))], 2)
                .expect("log(sqrt(3) + eps) should certify in the interior")
                .to_expr();
        assert!(log_series.domain_conditions().is_empty());

        let positive_diff = Expr::pow_rational(
            Expr::add([Expr::integer(2), -sqrt3, eps]),
            BigRational::new(1.into(), 2.into()),
        )
        .unwrap();
        assert!(
            multivariate_taylor(&positive_diff, &[(Symbol::new("eps"), Expr::integer(0))], 1)
                .is_ok()
        );
    }

    #[test]
    fn taylor_rejects_boundary_and_exterior_domain_points() {
        let eps = Expr::symbol("eps");
        let var = Symbol::new("eps");
        let half = BigRational::new(1.into(), 2.into());
        let three_halves = BigRational::new(3.into(), 2.into());
        let sqrt3 = Expr::pow_rational(Expr::integer(3), half.clone()).unwrap();

        let cases = [
            (
                Expr::pow_rational(eps.clone(), half.clone()).unwrap(),
                Expr::integer(0),
            ),
            (
                Expr::pow_rational(eps.clone(), three_halves).unwrap(),
                Expr::integer(0),
            ),
            (
                Expr::pow_rational(Expr::add([Expr::integer(-1), eps.clone()]), half.clone())
                    .unwrap(),
                Expr::integer(0),
            ),
            (
                Expr::pow_rational(Expr::add([-sqrt3, eps.clone()]), half.clone()).unwrap(),
                Expr::integer(0),
            ),
            (Expr::pow(eps.clone(), -1).unwrap(), Expr::integer(0)),
            (Expr::apply("log", [eps.clone()]), Expr::integer(0)),
            (
                Expr::pow_rational(
                    Expr::add([Expr::integer(1), -Expr::pow(eps.clone(), 2).unwrap()]),
                    half,
                )
                .unwrap(),
                Expr::integer(1),
            ),
            (
                Expr::pow(
                    Expr::add([Expr::integer(1), -spike_fa_expression(&eps)]),
                    -1,
                )
                .unwrap(),
                Expr::integer(1),
            ),
        ];
        for (expr, center) in cases {
            assert_eq!(
                multivariate_taylor(&expr, &[(var.clone(), center.clone())], 2),
                Err(MultivariateTaylorError::UncertifiedDomain),
                "expected UncertifiedDomain for {expr} at {center}"
            );
        }
    }
}
