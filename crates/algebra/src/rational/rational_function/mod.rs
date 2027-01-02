use std::{
    collections::HashMap,
    fmt,
    hash::{Hash, Hasher},
    sync::{Arc, OnceLock},
};

use num_rational::BigRational;
use num_traits::{One, Zero};
use thiserror::Error;

use crate::{Expr, ExprError, Polynomial, PolynomialError, Symbol};
#[cfg(test)]
use {crate::polynomial::Monomial, std::collections::BTreeMap};

mod compact_fraction;
mod gcd;
mod polynomial_ops;

#[cfg(test)]
use polynomial_ops::*;

use compact_fraction::CompactFrac;
pub(crate) use compact_fraction::exact_quotient;
pub use gcd::polynomial_gcd;
use polynomial_ops::polynomial_is_one;
pub(crate) use polynomial_ops::subtract_polynomials;

/// An exact rational function over Q in finitely many named variables.
///
/// The reduced integer streams have a positive denominator lead and minimal
/// variable supports. Sparse views are materialized only on demand, with the
/// denominator made monic in lexicographic order.
#[derive(Clone, Debug)]
pub struct RationalFunction(Arc<Reduced>);

#[derive(Debug)]
struct Reduced {
    value: CompactFrac,
    sparse: OnceLock<(Polynomial, Polynomial)>,
}

impl PartialEq for RationalFunction {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0) || self.0.value == other.0.value
    }
}

impl Eq for RationalFunction {}

impl Hash for RationalFunction {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.value.hash(state);
    }
}

/// Errors from exact rational-function operations.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum RationalFunctionError {
    /// A rational function cannot have the zero polynomial as denominator.
    #[error("rational-function denominator is the zero polynomial")]
    ZeroDenominator,
    /// The normalized function has a pole at the supplied evaluation point.
    #[error("rational function is undefined at the supplied point")]
    UndefinedAtPoint,
    /// Evaluation did not receive a value for a required symbol.
    #[error("no value supplied for symbol {0}")]
    MissingValue(String),
    /// An expression node is outside the rational-function fragment.
    #[error("unsupported rational-function expression: {0}")]
    UnsupportedExpression(String),
    /// The rational function does not have a polynomial value.
    #[error("rational function is not a polynomial")]
    NotPolynomial,
    /// An exponent exceeds the existing sparse polynomial exponent range.
    #[error("rational-function monomial exponent overflow")]
    ExponentOverflow,
    /// An internal exact-division invariant failed during GCD normalization.
    #[error("internal polynomial GCD invariant failed: {0}")]
    GcdInvariant(&'static str),
    /// An expression constructor rejected a strict-domain result.
    #[error(transparent)]
    Expression(#[from] ExprError),
    /// Existing polynomial arithmetic rejected an operation.
    #[error(transparent)]
    Polynomial(#[from] PolynomialError),
}

impl From<symrs_core::Cancelled> for RationalFunctionError {
    fn from(error: symrs_core::Cancelled) -> Self {
        Self::Polynomial(error.into())
    }
}

impl RationalFunction {
    /// Constructs and canonically normalizes numerator / denominator.
    ///
    /// Common multivariate polynomial factors are canceled. The remaining
    /// denominator is scaled to monic form. This is algebraic normalization:
    /// it does not retain pointwise holes that were removable in the source.
    ///
    /// # Errors
    /// Returns ZeroDenominator when denominator is the zero polynomial.
    pub fn new(
        numerator: Polynomial,
        denominator: Polynomial,
    ) -> Result<Self, RationalFunctionError> {
        if denominator.is_zero() {
            return Err(RationalFunctionError::ZeroDenominator);
        }
        if numerator.is_zero() {
            return Ok(Self::zero());
        }
        if polynomial_is_one(&denominator) {
            return Ok(Self::from_polynomial(numerator));
        }
        Ok(Self::from_compact(CompactFrac::new(
            &numerator,
            &denominator,
        )?))
    }

    fn from_compact(value: CompactFrac) -> Self {
        Self(Arc::new(Reduced {
            value: value.canonical(),
            sparse: OnceLock::new(),
        }))
    }

    fn sparse(&self) -> &(Polynomial, Polynomial) {
        self.0.sparse.get_or_init(|| self.0.value.polynomials())
    }

    /// Returns the canonical zero rational function.
    pub fn zero() -> Self {
        Self::from_rational(BigRational::zero())
    }

    /// Returns the canonical unit rational function.
    pub fn one() -> Self {
        Self::from_rational(BigRational::one())
    }

    /// Constructs a constant rational function.
    pub fn from_rational(value: BigRational) -> Self {
        Self::from_compact(CompactFrac::rational(&value))
    }

    /// Embeds a polynomial into the rational-function field.
    pub fn from_polynomial(polynomial: Polynomial) -> Self {
        Self::from_compact(CompactFrac::polynomial(&polynomial))
    }

    /// Embeds one named variable into the rational-function field.
    pub fn variable(symbol: Symbol) -> Self {
        Self::from_compact(CompactFrac::variable(
            &symbol,
            std::slice::from_ref(&symbol),
        ))
    }

    /// Returns the canonical sparse numerator.
    pub fn numerator(&self) -> &Polynomial {
        &self.sparse().0
    }

    /// Returns the canonical monic sparse denominator.
    pub fn denominator(&self) -> &Polynomial {
        &self.sparse().1
    }

    /// Returns true when this is the algebraic zero function.
    pub fn is_zero(&self) -> bool {
        self.0.value.is_zero()
    }

    /// Returns true when this function is exactly the constant one.
    pub fn is_one(&self) -> bool {
        self.0.value.is_one()
    }

    /// Returns the constant value when this function is in Q.
    pub fn as_rational(&self) -> Option<BigRational> {
        self.0.value.as_rational()
    }

    /// Returns the polynomial if the normalized denominator is one.
    pub fn to_polynomial(&self) -> Result<Polynomial, RationalFunctionError> {
        if self.0.value.is_polynomial() {
            Ok(self.numerator().clone())
        } else {
            Err(RationalFunctionError::NotPolynomial)
        }
    }

    /// Returns the additive inverse.
    pub fn neg(&self) -> Self {
        Self::from_compact(self.0.value.neg())
    }

    /// Estimates compact storage and any materialized sparse views.
    pub fn estimated_size_bytes(&self) -> usize {
        let compact = self.0.value.estimated_size_bytes();
        self.0.sparse.get().map_or(compact, |(num, den)| {
            compact
                .saturating_add(num.estimated_size_bytes())
                .saturating_add(den.estimated_size_bytes())
        })
    }

    /// Adds two rational functions over Q.
    pub fn add(&self, other: &Self) -> Result<Self, RationalFunctionError> {
        Ok(Self::from_compact(
            self.0.value.clone().add(other.0.value.clone(), false)?,
        ))
    }

    /// Subtracts other from this rational function.
    pub fn sub(&self, other: &Self) -> Result<Self, RationalFunctionError> {
        Ok(Self::from_compact(
            self.0.value.clone().add(other.0.value.clone(), true)?,
        ))
    }

    /// Multiplies two rational functions over Q.
    pub fn mul(&self, other: &Self) -> Result<Self, RationalFunctionError> {
        Ok(Self::from_compact(
            self.0.value.clone().mul(other.0.value.clone())?,
        ))
    }

    /// Divides this function by other.
    ///
    /// # Errors
    /// Returns ZeroDenominator when other is the zero rational function.
    pub fn div(&self, other: &Self) -> Result<Self, RationalFunctionError> {
        let inverse = other.0.value.clone().reciprocal()?;
        Ok(Self::from_compact(self.0.value.clone().mul(inverse)?))
    }

    /// Returns the multiplicative inverse.
    ///
    /// # Errors
    /// Returns ZeroDenominator for zero.
    pub fn reciprocal(&self) -> Result<Self, RationalFunctionError> {
        Ok(Self::from_compact(self.0.value.clone().reciprocal()?))
    }

    /// Raises this rational function to a nonnegative integer power.
    pub fn pow(&self, exponent: u32) -> Result<Self, RationalFunctionError> {
        match exponent {
            0 => Ok(Self::one()),
            1 => Ok(self.clone()),
            _ => Ok(Self::from_compact(self.0.value.pow(exponent)?)),
        }
    }

    /// Interprets an expression in the exact rational-function field.
    ///
    /// Supported value nodes are rational constants, symbols, addition,
    /// multiplication, and signed integer powers. This explicitly selects
    /// algebraic semantics: stored DomainCondition values are not part of the
    /// returned field element. Use simplify_expr_preserving_domain when source
    /// definedness must survive cancellation.
    pub fn from_expr_algebraic(expression: &Expr) -> Result<Self, RationalFunctionError> {
        Ok(Self::from_compact(CompactFrac::from_expr(expression)?))
    }

    /// Equivalent to `from_expr_algebraic(expression)?.to_expr()` without materializing
    /// intermediate rational-coefficient polynomial maps. Only the reduced denominator
    /// contributes a guard; use `simplify_expr_preserving_domain` to retain source holes.
    pub fn cancel_expr_algebraic(expression: &Expr) -> Result<Expr, RationalFunctionError> {
        let (numerator, denominator) = CompactFrac::from_expr(expression)?.expr_parts();
        quotient_expr(numerator, denominator)
    }

    /// Rewrites a rational expression while retaining its original guards.
    ///
    /// The algebraic value is reduced in Q(x_1, ..., x_n). The normalized
    /// value expression is rebuilt through existing Expr constructors, and
    /// all source domain conditions are merged back in. Removable holes stay
    /// excluded even when numerator and denominator factors cancel.
    /// Expressions outside the rational fragment are rejected without
    /// modifying the source expression.
    pub fn simplify_expr_preserving_domain(
        expression: &Expr,
    ) -> Result<Expr, RationalFunctionError> {
        Ok(Self::cancel_expr_algebraic(expression)?
            .with_conditions(expression.domain_conditions().iter().cloned()))
    }

    /// Converts this rational function to a strict expression.
    ///
    /// A nonconstant denominator is represented using a negative power, so
    /// the resulting expression carries the corresponding nonzero guard.
    pub fn to_expr(&self) -> Result<Expr, RationalFunctionError> {
        let (numerator, denominator) = self.0.value.expr_parts();
        quotient_expr(numerator, denominator)
    }

    /// Simultaneously substitutes exact rational functions for variables.
    ///
    /// Variables absent from replacements remain unchanged. Substitution is
    /// algebraic; a source-domain contract belongs to the Expr passed through
    /// simplify_expr_preserving_domain.
    pub fn substitute(
        &self,
        replacements: &HashMap<Symbol, Self>,
    ) -> Result<Self, RationalFunctionError> {
        let substituted = |polynomial: &Polynomial| -> Result<Self, RationalFunctionError> {
            let mut sum = Self::zero();
            for (monomial, coefficient) in &polynomial.terms {
                let mut term = Self::from_rational(coefficient.clone());
                for (symbol, exponent) in polynomial.variables.iter().zip(monomial.0.iter()) {
                    if *exponent == 0 {
                        continue;
                    }
                    let value = replacements
                        .get(symbol)
                        .cloned()
                        .unwrap_or_else(|| Self::variable(symbol.clone()));
                    term = term.mul(&value.pow(*exponent)?)?;
                }
                sum = sum.add(&term)?;
            }
            Ok(sum)
        };
        let numerator = substituted(self.numerator())?;
        let denominator = substituted(self.denominator())?;
        numerator.div(&denominator)
    }

    /// Differentiates by the quotient rule, reducing the result only once.
    ///
    /// # Errors
    /// Propagates cancellation and errors from polynomial arithmetic or normalization.
    pub fn partial_derivative(&self, variable: &Symbol) -> Result<Self, RationalFunctionError> {
        symrs_core::check_cancelled()?;
        let (numerator, denominator) = self.sparse();
        let dn = numerator.partial_derivative(variable);
        let dd = denominator.partial_derivative(variable);
        if dd.is_zero() {
            return Self::new(dn, denominator.clone());
        }
        let difference = dn.mul(denominator)? - numerator.mul(&dd)?;
        Self::new(difference, denominator.mul(denominator)?)
    }

    /// Evaluates at exact rational values for every variable in the reduced
    /// numerator and denominator.
    ///
    /// Returns MissingValue for an absent variable, or UndefinedAtPoint when
    /// the reduced denominator evaluates to zero.
    pub fn evaluate(
        &self,
        values: &HashMap<Symbol, BigRational>,
    ) -> Result<BigRational, RationalFunctionError> {
        let evaluate = |p: &Polynomial| {
            p.evaluate_rational(values).map_err(|error| match error {
                PolynomialError::MissingValue(name) => RationalFunctionError::MissingValue(name),
                error => error.into(),
            })
        };
        let numerator = evaluate(self.numerator())?;
        let denominator = evaluate(self.denominator())?;
        if denominator.is_zero() {
            return Err(RationalFunctionError::UndefinedAtPoint);
        }
        Ok(numerator / denominator)
    }
}

impl fmt::Display for RationalFunction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (numerator, denominator) = self.0.value.expr_parts();
        if self.0.value.is_polynomial() {
            return write!(f, "{numerator}");
        }
        write!(f, "({numerator}) / ({denominator})")
    }
}

impl Default for RationalFunction {
    fn default() -> Self {
        Self::zero()
    }
}

impl std::ops::Neg for &RationalFunction {
    type Output = RationalFunction;

    fn neg(self) -> RationalFunction {
        RationalFunction::neg(self)
    }
}

impl std::ops::Neg for RationalFunction {
    type Output = RationalFunction;

    fn neg(self) -> RationalFunction {
        RationalFunction::neg(&self)
    }
}

impl From<Polynomial> for RationalFunction {
    fn from(polynomial: Polynomial) -> Self {
        Self::from_polynomial(polynomial)
    }
}

impl From<BigRational> for RationalFunction {
    fn from(value: BigRational) -> Self {
        Self::from_rational(value)
    }
}

fn quotient_expr(numerator: Expr, denominator: Expr) -> Result<Expr, RationalFunctionError> {
    if denominator.as_rational().is_some_and(One::is_one) {
        return Ok(numerator);
    }
    Ok(Expr::mul([numerator, Expr::pow(denominator, -1)?]))
}

#[cfg(test)]
mod tests;
