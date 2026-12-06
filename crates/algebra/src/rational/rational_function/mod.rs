use std::{
    collections::{BTreeMap, HashMap},
    fmt,
};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use thiserror::Error;

use crate::modular_coprime::certifies_coprime;
use crate::polynomial::Monomial;
use crate::structured_coprime::certifies_coprime_linear_powers;
use crate::{Expr, ExprError, ExprView, Polynomial, PolynomialError, Symbol};

mod gcd;
mod polynomial_ops;

#[cfg(test)]
use polynomial_ops::*;

pub use gcd::polynomial_gcd;
use polynomial_ops::{
    add_polynomials, aligned, canonical_support, constant_polynomial, leading_term,
    polynomial_is_one, scale_polynomial,
};
pub(crate) use polynomial_ops::{exact_quotient, multiply_polynomials, subtract_polynomials};

/// An exact rational function over Q in finitely many named variables.
///
/// Values are stored as a reduced pair of sparse Polynomial values. The
/// denominator is nonzero and monic, and zero is always represented as 0/1.
/// Variable names are ordered lexicographically; the leading term used for
/// monic normalization is the greatest exponent vector in pure lexicographic
/// order under that variable order.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct RationalFunction {
    numerator: Polynomial,
    denominator: Polynomial,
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
        let numerator = canonical_support(numerator);
        let denominator = canonical_support(denominator);
        if denominator.is_zero() {
            return Err(RationalFunctionError::ZeroDenominator);
        }
        if numerator.is_zero() {
            return Ok(Self::zero());
        }

        let common = polynomial_gcd(&numerator, &denominator)?;
        let mut numerator = exact_quotient(&numerator, &common)?;
        let mut denominator = exact_quotient(&denominator, &common)?;
        let (_, leading_coefficient) = leading_term(&denominator).ok_or(
            RationalFunctionError::GcdInvariant("normalized denominator has no leading term"),
        )?;
        let scale = BigRational::one() / leading_coefficient;
        numerator = scale_polynomial(&numerator, &scale);
        denominator = scale_polynomial(&denominator, &scale);

        Ok(Self {
            numerator: canonical_support(numerator),
            denominator: canonical_support(denominator),
        })
    }

    /// Returns the canonical zero rational function.
    pub fn zero() -> Self {
        Self {
            numerator: Polynomial::zero(),
            denominator: Polynomial::one(),
        }
    }

    /// Returns the canonical unit rational function.
    pub fn one() -> Self {
        Self {
            numerator: Polynomial::one(),
            denominator: Polynomial::one(),
        }
    }

    /// Constructs a constant rational function.
    pub fn from_rational(value: BigRational) -> Self {
        Self {
            numerator: constant_polynomial(value),
            denominator: Polynomial::one(),
        }
    }

    /// Embeds a polynomial into the rational-function field.
    pub fn from_polynomial(polynomial: Polynomial) -> Self {
        Self {
            numerator: canonical_support(polynomial),
            denominator: Polynomial::one(),
        }
    }

    /// Embeds one named variable into the rational-function field.
    pub fn variable(symbol: Symbol) -> Self {
        let numerator = Polynomial {
            variables: vec![symbol],
            terms: BTreeMap::from([(Monomial(vec![1].into_boxed_slice()), BigRational::one())]),
        };
        Self {
            numerator,
            denominator: Polynomial::one(),
        }
    }

    /// Returns the canonical sparse numerator.
    pub fn numerator(&self) -> &Polynomial {
        &self.numerator
    }

    /// Returns the canonical monic sparse denominator.
    pub fn denominator(&self) -> &Polynomial {
        &self.denominator
    }

    /// Returns true when this is the algebraic zero function.
    pub fn is_zero(&self) -> bool {
        self.numerator.is_zero()
    }

    /// Returns true when this function is exactly the constant one.
    pub fn is_one(&self) -> bool {
        polynomial_is_one(&self.numerator) && polynomial_is_one(&self.denominator)
    }

    /// Returns the constant value when this function is in Q.
    pub fn as_rational(&self) -> Option<BigRational> {
        if !polynomial_is_one(&self.denominator) {
            return None;
        }
        if self.numerator.is_zero() {
            return Some(BigRational::zero());
        }
        if self.numerator.variables.is_empty() {
            return self.numerator.terms.values().next().cloned();
        }
        None
    }

    /// Returns the polynomial if the normalized denominator is one.
    pub fn to_polynomial(&self) -> Result<Polynomial, RationalFunctionError> {
        if polynomial_is_one(&self.denominator) {
            Ok(self.numerator.clone())
        } else {
            Err(RationalFunctionError::NotPolynomial)
        }
    }

    /// Returns the additive inverse.
    pub fn neg(&self) -> Self {
        Self {
            numerator: scale_polynomial(&self.numerator, &-BigRational::one()),
            denominator: self.denominator.clone(),
        }
    }

    /// Estimates owned storage for the two sparse polynomials.
    pub fn estimated_size_bytes(&self) -> usize {
        self.numerator
            .estimated_size_bytes()
            .saturating_add(self.denominator.estimated_size_bytes())
    }

    /// Adds two rational functions over Q.
    pub fn add(&self, other: &Self) -> Result<Self, RationalFunctionError> {
        if let Some((numerator, denominator)) = combine_with_coprime_denominators(
            &self.numerator,
            &self.denominator,
            &other.numerator,
            &other.denominator,
            false,
        )? {
            return Ok(Self {
                numerator,
                denominator,
            });
        }
        let left = multiply_polynomials(&self.numerator, &other.denominator)?;
        let right = multiply_polynomials(&other.numerator, &self.denominator)?;
        let numerator = add_polynomials(&left, &right)?;
        let denominator = multiply_polynomials(&self.denominator, &other.denominator)?;
        Self::new(numerator, denominator)
    }

    /// Subtracts other from this rational function.
    pub fn sub(&self, other: &Self) -> Result<Self, RationalFunctionError> {
        if let Some((numerator, denominator)) = combine_with_coprime_denominators(
            &self.numerator,
            &self.denominator,
            &other.numerator,
            &other.denominator,
            true,
        )? {
            return Ok(Self {
                numerator,
                denominator,
            });
        }
        let left = multiply_polynomials(&self.numerator, &other.denominator)?;
        let right = multiply_polynomials(&other.numerator, &self.denominator)?;
        let numerator = subtract_polynomials(&left, &right)?;
        let denominator = multiply_polynomials(&self.denominator, &other.denominator)?;
        Self::new(numerator, denominator)
    }

    /// Multiplies two rational functions over Q.
    pub fn mul(&self, other: &Self) -> Result<Self, RationalFunctionError> {
        Self::new(
            multiply_polynomials(&self.numerator, &other.numerator)?,
            multiply_polynomials(&self.denominator, &other.denominator)?,
        )
    }

    /// Divides this function by other.
    ///
    /// # Errors
    /// Returns ZeroDenominator when other is the zero rational function.
    pub fn div(&self, other: &Self) -> Result<Self, RationalFunctionError> {
        if other.is_zero() {
            return Err(RationalFunctionError::ZeroDenominator);
        }
        Self::new(
            multiply_polynomials(&self.numerator, &other.denominator)?,
            multiply_polynomials(&self.denominator, &other.numerator)?,
        )
    }

    /// Returns the multiplicative inverse.
    ///
    /// # Errors
    /// Returns ZeroDenominator for zero.
    pub fn reciprocal(&self) -> Result<Self, RationalFunctionError> {
        if self.is_zero() {
            return Err(RationalFunctionError::ZeroDenominator);
        }
        Self::new(self.denominator.clone(), self.numerator.clone())
    }

    /// Raises this rational function to a nonnegative integer power.
    pub fn pow(&self, exponent: u32) -> Result<Self, RationalFunctionError> {
        let mut exponent = exponent;
        let mut result = Self::one();
        let mut base = self.clone();
        while exponent > 0 {
            if exponent & 1 == 1 {
                result = result.mul(&base)?;
            }
            exponent >>= 1;
            if exponent > 0 {
                base = base.mul(&base)?;
            }
        }
        Ok(result)
    }

    /// Interprets an expression in the exact rational-function field.
    ///
    /// Supported value nodes are rational constants, symbols, addition,
    /// multiplication, and signed integer powers. This explicitly selects
    /// algebraic semantics: stored DomainCondition values are not part of the
    /// returned field element. Use simplify_expr_preserving_domain when source
    /// definedness must survive cancellation.
    pub fn from_expr_algebraic(expression: &Expr) -> Result<Self, RationalFunctionError> {
        match expression.view() {
            ExprView::Rational(value) => Ok(Self::from_rational(value.clone())),
            ExprView::Symbol(symbol) => Ok(Self::variable(symbol.clone())),
            ExprView::Add(terms) => {
                let mut result = Self::zero();
                for term in terms {
                    result = result.add(&Self::from_expr_algebraic(term)?)?;
                }
                Ok(result)
            }
            ExprView::Mul(factors) => {
                let mut result = Self::one();
                for factor in factors {
                    result = result.mul(&Self::from_expr_algebraic(factor)?)?;
                }
                Ok(result)
            }
            ExprView::Pow { base, exponent } => {
                let is_negative = exponent.is_negative();
                let magnitude = exponent
                    .abs()
                    .to_u32()
                    .ok_or(RationalFunctionError::ExponentOverflow)?;
                let value = Self::from_expr_algebraic(base)?.pow(magnitude)?;
                if is_negative {
                    value.reciprocal()
                } else {
                    Ok(value)
                }
            }
            ExprView::Function { .. } => Err(RationalFunctionError::UnsupportedExpression(
                expression.to_string(),
            )),
            ExprView::RationalPow { .. } => Err(RationalFunctionError::UnsupportedExpression(
                expression.to_string(),
            )),
        }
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
        let source_conditions = expression.domain_conditions().to_vec();
        let algebraic = Self::from_expr_algebraic(expression)?;
        Ok(algebraic.to_expr()?.with_conditions(source_conditions))
    }

    /// Converts this rational function to a strict expression.
    ///
    /// A nonconstant denominator is represented using a negative power, so
    /// the resulting expression carries the corresponding nonzero guard.
    pub fn to_expr(&self) -> Result<Expr, RationalFunctionError> {
        let numerator = self.numerator.to_expr();
        if polynomial_is_one(&self.denominator) {
            return Ok(numerator);
        }
        let inverse = Expr::pow(self.denominator.to_expr(), BigInt::from(-1))?;
        Ok(Expr::mul([numerator, inverse]))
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
        let numerator = substituted(&self.numerator)?;
        let denominator = substituted(&self.denominator)?;
        numerator.div(&denominator)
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
        let numerator = evaluate_polynomial(&self.numerator, values)?;
        let denominator = evaluate_polynomial(&self.denominator, values)?;
        if denominator.is_zero() {
            return Err(RationalFunctionError::UndefinedAtPoint);
        }
        Ok(numerator / denominator)
    }
}

impl fmt::Display for RationalFunction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let numerator = self.numerator.to_expr();
        if polynomial_is_one(&self.denominator) {
            return write!(f, "{numerator}");
        }
        write!(f, "({numerator}) / ({})", self.denominator.to_expr())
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

/// Combines reduced polynomial fractions whose denominators are certified coprime.
///
/// Returns the unreduced-by-GCD canonical pair, or `None` when the denominators
/// are not certified coprime and the caller must fall back to full normalization.
fn combine_with_coprime_denominators(
    left_numerator: &Polynomial,
    left_denominator: &Polynomial,
    right_numerator: &Polynomial,
    right_denominator: &Polynomial,
    subtract: bool,
) -> Result<Option<(Polynomial, Polynomial)>, RationalFunctionError> {
    let denominators_coprime =
        if polynomial_is_one(left_denominator) || polynomial_is_one(right_denominator) {
            true
        } else {
            let (left_denominator, right_denominator, _) =
                aligned(left_denominator, right_denominator)?;
            certifies_coprime(&left_denominator, &right_denominator)
                || certifies_coprime_linear_powers(&left_denominator, &right_denominator)
        };
    if !denominators_coprime {
        return Ok(None);
    }

    let left_product = multiply_polynomials(left_numerator, right_denominator)?;
    let right_product = multiply_polynomials(right_numerator, left_denominator)?;
    let numerator = if subtract {
        subtract_polynomials(&left_product, &right_product)?
    } else {
        add_polynomials(&left_product, &right_product)?
    };
    if numerator.is_zero() {
        return Ok(Some((Polynomial::zero(), Polynomial::one())));
    }
    let denominator = multiply_polynomials(left_denominator, right_denominator)?;

    // Both inputs are reduced and d1,d2 are coprime. Modulo any irreducible
    // divisor of d1*d2, the numerator reduces to n1*d2 or +/-n2*d1, which is
    // nonzero; hence the output pair is already reduced. Monic d1,d2 make the
    // product denominator monic as well, so it is canonical without another GCD.
    Ok(Some((
        canonical_support(numerator),
        canonical_support(denominator),
    )))
}

fn evaluate_polynomial(
    polynomial: &Polynomial,
    values: &HashMap<Symbol, BigRational>,
) -> Result<BigRational, RationalFunctionError> {
    let mut sum = BigRational::zero();
    for (monomial, coefficient) in &polynomial.terms {
        let mut term = coefficient.clone();
        for (symbol, exponent) in polynomial.variables.iter().zip(monomial.0.iter()) {
            let value = values
                .get(symbol)
                .ok_or_else(|| RationalFunctionError::MissingValue(symbol.name().to_owned()))?;
            term *= rational_power(value, *exponent);
        }
        sum += term;
    }
    Ok(sum)
}

fn rational_power(value: &BigRational, mut exponent: u32) -> BigRational {
    let mut result = BigRational::one();
    let mut base = value.clone();
    while exponent > 0 {
        if exponent & 1 == 1 {
            result *= &base;
        }
        exponent >>= 1;
        if exponent > 0 {
            base = &base * &base;
        }
    }
    result
}

#[cfg(test)]
mod tests;
