//! Total-degree Taylor polynomials and formal univariate Laurent arithmetic.

#![allow(clippy::mutable_key_type)] // Expr hashes do not depend on their derived hash cache.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use thiserror::Error;

use crate::{DomainCondition, ExactConstant, Expr, ExprError, ExprView, Symbol};

use super::calculus::{DifferentiationError, REAL_POSITIVE_DOMAIN_PREDICATE, differentiate};
use super::laurent::{LaurentError, laurent_series};
use super::series::MAX_TAYLOR_SERIES_POWER_EXPONENT;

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
/// integer powers, and unary `exp`, `sin`, `cos`, and `log` (also capitalized).
/// Centers can be symbolic but must not depend on any of the expansion variables.
/// A pole or log needs a rational centered base/argument provably nonzero or
/// positive, respectively. Unknown heads, rational powers, and opaque predicates
/// are rejected. The local statement is for each fixed real parameter value.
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
    let mut terms = Vec::new();
    collect_taylor_terms(
        expression.clone(),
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
        if let ExprView::Function {
            function,
            args: [argument],
        } = node.view()
            && matches!(function.name(), "log" | "Log")
        {
            obligations.insert(DomainCondition::predicate(
                REAL_POSITIVE_DOMAIN_PREDICATE,
                [argument.clone()],
            ));
        }
    });
    for condition in obligations {
        let certified = match &condition {
            DomainCondition::NonZero(operand) => centered_value(operand, centers, &mut memo)?
                .as_rational()
                .is_some_and(|value| !value.is_zero()),
            DomainCondition::Predicate { name, args }
                if name.as_ref() == REAL_POSITIVE_DOMAIN_PREDICATE && args.len() == 1 =>
            {
                centered_value(&args[0], centers, &mut memo)?
                    .as_rational()
                    .is_some_and(Signed::is_positive)
            }
            DomainCondition::Predicate { .. } => false,
        };
        if !certified {
            return Err(MultivariateTaylorError::UncertifiedDomain);
        }
        conditions.insert(condition);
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
        terms.push(Expr::mul([coefficient, monomial.clone()]));
        return Ok(());
    }
    let ((variable, shift), rest) = shifts.split_first().expect("nonempty shifts");
    let mut factorial = BigInt::one();
    for degree in 0..=remaining {
        let term = if degree == 0 {
            monomial.clone()
        } else {
            derivative = differentiate(&derivative, variable)?;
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
            match expression.view() {
                ExprView::Add(_) => Expr::add(evaluated),
                _ => Expr::mul(evaluated),
            }
        }
        ExprView::Pow { base, exponent } => {
            if exponent.abs() > BigInt::from(MAX_TAYLOR_SERIES_POWER_EXPONENT) {
                return Err(MultivariateTaylorError::WorkLimit);
            }
            let base = centered_value(base, centers, memo)?;
            if !exponent.is_positive() && !base.as_rational().is_some_and(|value| !value.is_zero())
            {
                return Err(MultivariateTaylorError::UncertifiedDomain);
            }
            Expr::pow(base, exponent.clone())?
        }
        ExprView::RationalPow { .. } => {
            return Err(MultivariateTaylorError::UnsupportedExpression(
                "rational power".into(),
            ));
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
                _ => return Err(MultivariateTaylorError::UnsupportedExpression(name.into())),
            }
        }
    };
    memo.insert(expression.clone(), value.clone());
    Ok(value)
}

fn centered_function(name: &str, argument: Expr) -> Result<Expr, MultivariateTaylorError> {
    let rational = argument.as_rational();
    let (canonical, identity) = match name {
        "exp" | "Exp" => ("exp", rational.is_some_and(Zero::is_zero).then_some(1)),
        "sin" | "Sin" => ("sin", rational.is_some_and(Zero::is_zero).then_some(0)),
        "cos" | "Cos" => ("cos", rational.is_some_and(Zero::is_zero).then_some(1)),
        "log" | "Log" if rational.is_some_and(Signed::is_positive) => {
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
