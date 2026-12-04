use std::collections::HashMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};

use crate::{Expr, ExprView, Polynomial, Symbol};

use super::polynomial_ops::polynomial_is_one;
use super::{RationalFunction, RationalFunctionError};

impl RationalFunction {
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

pub(super) fn evaluate_polynomial(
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
