//! Reusable univariate polynomial queries over exact symbolic expressions.
//!
//! Selected-variable queries treat every subexpression independent of that
//! variable as a coefficient. Division specializes these coefficients to the
//! existing rational-function field over Q in the other symbols.

use std::collections::{BTreeMap, HashSet};

use num_bigint::BigInt;
use num_traits::{One, Signed, ToPrimitive, Zero};
use thiserror::Error;

use crate::{
    DomainCondition, Expr, ExprError, ExprView, Polynomial, PolynomialError, RationalFunction,
    RationalFunctionError, Symbol,
};

/// Result of a polynomial query or an operation requiring polynomial input.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PolynomialUtilityOutcome<T> {
    /// The requested property or value was established exactly.
    Value(T),
    /// The expression is known not to be a polynomial in the requested sense.
    NotPolynomial,
    /// The current representation cannot establish the requested result.
    Unsupported(PolynomialUtilityUnsupported),
}

/// A reason a polynomial utility could not establish a result.
#[derive(Clone, Copy, Debug, Eq, Error, PartialEq)]
pub enum PolynomialUtilityUnsupported {
    /// A domain restriction prevents treating the expression as a plain Q-polynomial.
    #[error("domain-restricted expression is outside the plain Q-polynomial representation")]
    DomainRestricted,
    /// A domain condition depends on the selected polynomial variable.
    #[error("domain restriction depends on the selected polynomial variable")]
    DomainConditionDependsOnVariable,
    /// The degree exceeds the sparse polynomial representation's u32 exponent range.
    #[error("polynomial degree exceeds the supported u32 range")]
    DegreeOverflow,
    /// A division coefficient is not in the exact rational-function field over Q.
    #[error("division coefficient is outside the exact rational-function field over Q")]
    CoefficientDomain,
    /// Coefficient form is not a symbol or a nonnegative power of one symbol.
    #[error("coefficient form is outside the supported variable-monomial forms")]
    CoefficientForm,
}

/// Errors from polynomial quotient/remainder operations.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum PolynomialUtilityError {
    /// The divisor is the zero polynomial in the selected variable.
    #[error("cannot divide by the zero polynomial")]
    DivisionByZero,
    /// Exact expression construction failed.
    #[error(transparent)]
    Expression(#[from] ExprError),
    /// Exact rational-function coefficient arithmetic failed.
    #[error(transparent)]
    RationalFunction(#[from] RationalFunctionError),
    /// A polynomial division invariant failed despite exact coefficient arithmetic.
    #[error("polynomial division invariant failed: {0}")]
    DivisionInvariant(&'static str),
}

/// Exact quotient and remainder from univariate Euclidean division.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PolynomialDivision {
    quotient: Expr,
    remainder: Expr,
}

impl PolynomialDivision {
    /// Returns the quotient, whose coefficients may be rational functions in
    /// symbols other than the selected variable.
    pub fn quotient(&self) -> &Expr {
        &self.quotient
    }

    /// Returns the remainder, with degree strictly less than the divisor's
    /// degree (or zero when the divisor is a nonzero constant).
    pub fn remainder(&self) -> &Expr {
        &self.remainder
    }
}

/// Tests whether an expression is a polynomial over Q in all of its symbols,
/// returning its total degree. The zero polynomial has no degree (None).
pub fn polynomial_in_all_variables(expression: &Expr) -> PolynomialUtilityOutcome<Option<u32>> {
    if !expression.domain_conditions().is_empty() {
        return PolynomialUtilityOutcome::Unsupported(
            PolynomialUtilityUnsupported::DomainRestricted,
        );
    }

    let polynomial = match Polynomial::from_expr(expression) {
        Ok(polynomial) => polynomial,
        Err(PolynomialError::DomainRestricted) => {
            return PolynomialUtilityOutcome::Unsupported(
                PolynomialUtilityUnsupported::DomainRestricted,
            );
        }
        Err(PolynomialError::ExponentOverflow) => {
            return PolynomialUtilityOutcome::Unsupported(
                PolynomialUtilityUnsupported::DegreeOverflow,
            );
        }
        Err(PolynomialError::UnsupportedExpression(_)) => {
            return PolynomialUtilityOutcome::NotPolynomial;
        }
        Err(PolynomialError::MissingValue(_)) => {
            return PolynomialUtilityOutcome::NotPolynomial;
        }
    };

    let mut degree = None;
    for (exponents, _) in polynomial.terms() {
        let Some(total) = exponents
            .iter()
            .try_fold(0u32, |total, exponent| total.checked_add(*exponent))
        else {
            return PolynomialUtilityOutcome::Unsupported(
                PolynomialUtilityUnsupported::DegreeOverflow,
            );
        };
        degree = Some(degree.map_or(total, |current: u32| current.max(total)));
    }
    PolynomialUtilityOutcome::Value(degree)
}

/// Returns whether an expression is a polynomial in every symbol it contains.
pub fn polynomial_q(expression: &Expr) -> PolynomialUtilityOutcome<bool> {
    match polynomial_in_all_variables(expression) {
        PolynomialUtilityOutcome::Value(_) => PolynomialUtilityOutcome::Value(true),
        PolynomialUtilityOutcome::NotPolynomial => PolynomialUtilityOutcome::Value(false),
        PolynomialUtilityOutcome::Unsupported(reason) => {
            PolynomialUtilityOutcome::Unsupported(reason)
        }
    }
}

/// Tests whether an expression is polynomial in variable, returning its degree
/// in that variable. Any x-free subexpression is allowed as a coefficient;
/// consequently this can be true even when the expression is not a Q-polynomial
/// in all symbols. The zero polynomial has degree None.
pub fn polynomial_in_variable(
    expression: &Expr,
    variable: &Symbol,
) -> PolynomialUtilityOutcome<Option<u32>> {
    let degree = degree_in_value(expression, variable);
    if matches!(&degree, PolynomialUtilityOutcome::Value(_))
        && domain_condition_mentions(expression, variable)
    {
        return PolynomialUtilityOutcome::Unsupported(
            PolynomialUtilityUnsupported::DomainConditionDependsOnVariable,
        );
    }
    degree
}

/// Returns whether an expression is polynomial in variable.
pub fn polynomial_q_in(expression: &Expr, variable: &Symbol) -> PolynomialUtilityOutcome<bool> {
    match polynomial_in_variable(expression, variable) {
        PolynomialUtilityOutcome::Value(_) => PolynomialUtilityOutcome::Value(true),
        PolynomialUtilityOutcome::NotPolynomial => PolynomialUtilityOutcome::Value(false),
        PolynomialUtilityOutcome::Unsupported(reason) => {
            PolynomialUtilityOutcome::Unsupported(reason)
        }
    }
}

/// Tests whether an expression is polynomial in variable with degree at most
/// maximum_degree. The zero polynomial satisfies every nonnegative bound.
pub fn polynomial_q_in_degree_at_most(
    expression: &Expr,
    variable: &Symbol,
    maximum_degree: u32,
) -> PolynomialUtilityOutcome<bool> {
    match polynomial_in_variable(expression, variable) {
        PolynomialUtilityOutcome::Value(degree) => {
            PolynomialUtilityOutcome::Value(degree.is_none_or(|degree| degree <= maximum_degree))
        }
        PolynomialUtilityOutcome::NotPolynomial => PolynomialUtilityOutcome::Value(false),
        PolynomialUtilityOutcome::Unsupported(reason) => {
            PolynomialUtilityOutcome::Unsupported(reason)
        }
    }
}

/// Extracts the exact coefficient of variable^degree.
///
/// Coefficients may be arbitrary expressions independent of variable, and are
/// returned as expressions. Input domain conditions are preserved; a condition
/// involving the selected variable is reported as unsupported.
pub fn coefficient_in_variable(
    expression: &Expr,
    variable: &Symbol,
    degree: u32,
) -> PolynomialUtilityOutcome<Expr> {
    let mut coefficients = match coefficients_up_to(expression, variable, degree) {
        PolynomialUtilityOutcome::Value(coefficients) => coefficients,
        PolynomialUtilityOutcome::NotPolynomial => {
            return PolynomialUtilityOutcome::NotPolynomial;
        }
        PolynomialUtilityOutcome::Unsupported(reason) => {
            return PolynomialUtilityOutcome::Unsupported(reason);
        }
    };
    let coefficient = coefficients
        .remove(&degree)
        .unwrap_or_else(|| Expr::integer(0));
    PolynomialUtilityOutcome::Value(
        coefficient.with_conditions(expression.domain_conditions().iter().cloned()),
    )
}

/// Extracts the coefficient of a variable form. Supported forms are a symbol
/// or a positive integer power of one symbol; other forms are explicit
/// Unsupported outcomes rather than guessed coefficients.
pub fn coefficient_of_form(expression: &Expr, form: &Expr) -> PolynomialUtilityOutcome<Expr> {
    if !form.domain_conditions().is_empty() {
        return PolynomialUtilityOutcome::Unsupported(
            PolynomialUtilityUnsupported::CoefficientForm,
        );
    }
    match form.view() {
        ExprView::Symbol(variable) => coefficient_in_variable(expression, variable, 1),
        ExprView::Pow { base, exponent } => {
            let ExprView::Symbol(variable) = base.view() else {
                return PolynomialUtilityOutcome::Unsupported(
                    PolynomialUtilityUnsupported::CoefficientForm,
                );
            };
            if exponent.is_negative() {
                return PolynomialUtilityOutcome::Unsupported(
                    PolynomialUtilityUnsupported::CoefficientForm,
                );
            }
            let Some(degree) = exponent.to_u32() else {
                return PolynomialUtilityOutcome::Unsupported(
                    PolynomialUtilityUnsupported::DegreeOverflow,
                );
            };
            coefficient_in_variable(expression, variable, degree)
        }
        _ => PolynomialUtilityOutcome::Unsupported(PolynomialUtilityUnsupported::CoefficientForm),
    }
}

/// Extracts the leading coefficient in variable; the zero polynomial has
/// leading coefficient zero.
pub fn leading_coefficient_in_variable(
    expression: &Expr,
    variable: &Symbol,
) -> PolynomialUtilityOutcome<Expr> {
    match polynomial_in_variable(expression, variable) {
        PolynomialUtilityOutcome::Value(None) => PolynomialUtilityOutcome::Value(
            Expr::integer(0).with_conditions(expression.domain_conditions().iter().cloned()),
        ),
        PolynomialUtilityOutcome::Value(Some(degree)) => {
            coefficient_in_variable(expression, variable, degree)
        }
        PolynomialUtilityOutcome::NotPolynomial => PolynomialUtilityOutcome::NotPolynomial,
        PolynomialUtilityOutcome::Unsupported(reason) => {
            PolynomialUtilityOutcome::Unsupported(reason)
        }
    }
}

/// Divides dividend by divisor as polynomials in variable over the field
/// Q(other symbols). Thus the remainder has lower degree in variable; the
/// quotient and remainder may contain guarded rational-function coefficients.
///
/// Expressions with a non-polynomial selected-variable part are reported as
/// NotPolynomial. Division supports rational-function coefficients over Q;
/// coefficients involving functions outside that field are Unsupported.
pub fn polynomial_quotient_remainder(
    dividend: &Expr,
    divisor: &Expr,
    variable: &Symbol,
) -> Result<PolynomialUtilityOutcome<PolynomialDivision>, PolynomialUtilityError> {
    let dividend_degree = match polynomial_in_variable(dividend, variable) {
        PolynomialUtilityOutcome::Value(degree) => degree,
        PolynomialUtilityOutcome::NotPolynomial => {
            return Ok(PolynomialUtilityOutcome::NotPolynomial);
        }
        PolynomialUtilityOutcome::Unsupported(reason) => {
            return Ok(PolynomialUtilityOutcome::Unsupported(reason));
        }
    };
    let divisor_degree = match polynomial_in_variable(divisor, variable) {
        PolynomialUtilityOutcome::Value(degree) => degree,
        PolynomialUtilityOutcome::NotPolynomial => {
            return Ok(PolynomialUtilityOutcome::NotPolynomial);
        }
        PolynomialUtilityOutcome::Unsupported(reason) => {
            return Ok(PolynomialUtilityOutcome::Unsupported(reason));
        }
    };
    if divisor_degree.is_none() {
        return Err(PolynomialUtilityError::DivisionByZero);
    }

    let dividend_coefficients = match field_coefficients(dividend, variable, dividend_degree)? {
        PolynomialUtilityOutcome::Value(coefficients) => coefficients,
        PolynomialUtilityOutcome::NotPolynomial => {
            return Ok(PolynomialUtilityOutcome::NotPolynomial);
        }
        PolynomialUtilityOutcome::Unsupported(reason) => {
            return Ok(PolynomialUtilityOutcome::Unsupported(reason));
        }
    };
    let divisor_coefficients = match field_coefficients(divisor, variable, divisor_degree)? {
        PolynomialUtilityOutcome::Value(coefficients) => coefficients,
        PolynomialUtilityOutcome::NotPolynomial => {
            return Ok(PolynomialUtilityOutcome::NotPolynomial);
        }
        PolynomialUtilityOutcome::Unsupported(reason) => {
            return Ok(PolynomialUtilityOutcome::Unsupported(reason));
        }
    };
    let Some((divisor_leading_degree, divisor_leading_coefficient)) =
        divisor_coefficients.last_key_value()
    else {
        return Err(PolynomialUtilityError::DivisionByZero);
    };

    let mut remainder = dividend_coefficients.clone();
    let mut quotient = BTreeMap::new();
    while let Some((remainder_degree, remainder_leading_coefficient)) = remainder
        .last_key_value()
        .map(|(degree, coefficient)| (*degree, coefficient.clone()))
    {
        if remainder_degree < *divisor_leading_degree {
            break;
        }
        let shift = remainder_degree - *divisor_leading_degree;
        let quotient_coefficient =
            remainder_leading_coefficient.div(divisor_leading_coefficient)?;
        add_field_coefficient(&mut quotient, shift, quotient_coefficient.clone())?;

        for (degree, coefficient) in &divisor_coefficients {
            let Some(product_degree) = (*degree).checked_add(shift) else {
                return Err(PolynomialUtilityError::DivisionInvariant(
                    "coefficient degree overflow during cancellation",
                ));
            };
            let product = quotient_coefficient.mul(coefficient)?;
            add_field_coefficient(&mut remainder, product_degree, product.neg())?;
        }
        if remainder
            .last_key_value()
            .is_some_and(|(degree, _)| *degree >= remainder_degree)
        {
            return Err(PolynomialUtilityError::DivisionInvariant(
                "leading degree did not decrease",
            ));
        }
    }

    if !reconstructs_exactly(
        &dividend_coefficients,
        &divisor_coefficients,
        &quotient,
        &remainder,
    )? {
        return Err(PolynomialUtilityError::DivisionInvariant(
            "quotient and remainder do not reconstruct the dividend",
        ));
    }
    if remainder
        .last_key_value()
        .is_some_and(|(degree, _)| degree >= divisor_leading_degree)
    {
        return Err(PolynomialUtilityError::DivisionInvariant(
            "remainder degree is not below divisor degree",
        ));
    }

    let mut conditions = dividend.domain_conditions().to_vec();
    conditions.extend(divisor.domain_conditions().iter().cloned());
    let quotient =
        field_polynomial_to_expr(&quotient, variable)?.with_conditions(conditions.clone());
    let remainder = field_polynomial_to_expr(&remainder, variable)?.with_conditions(conditions);
    Ok(PolynomialUtilityOutcome::Value(PolynomialDivision {
        quotient,
        remainder,
    }))
}

/// Returns the quotient from exact polynomial division.
pub fn polynomial_quotient(
    dividend: &Expr,
    divisor: &Expr,
    variable: &Symbol,
) -> Result<PolynomialUtilityOutcome<Expr>, PolynomialUtilityError> {
    Ok(
        match polynomial_quotient_remainder(dividend, divisor, variable)? {
            PolynomialUtilityOutcome::Value(division) => {
                PolynomialUtilityOutcome::Value(division.quotient)
            }
            PolynomialUtilityOutcome::NotPolynomial => PolynomialUtilityOutcome::NotPolynomial,
            PolynomialUtilityOutcome::Unsupported(reason) => {
                PolynomialUtilityOutcome::Unsupported(reason)
            }
        },
    )
}

/// Returns the remainder from exact polynomial division.
pub fn polynomial_remainder(
    dividend: &Expr,
    divisor: &Expr,
    variable: &Symbol,
) -> Result<PolynomialUtilityOutcome<Expr>, PolynomialUtilityError> {
    Ok(
        match polynomial_quotient_remainder(dividend, divisor, variable)? {
            PolynomialUtilityOutcome::Value(division) => {
                PolynomialUtilityOutcome::Value(division.remainder)
            }
            PolynomialUtilityOutcome::NotPolynomial => PolynomialUtilityOutcome::NotPolynomial,
            PolynomialUtilityOutcome::Unsupported(reason) => {
                PolynomialUtilityOutcome::Unsupported(reason)
            }
        },
    )
}

fn degree_in_value(expression: &Expr, variable: &Symbol) -> PolynomialUtilityOutcome<Option<u32>> {
    if is_exact_zero(expression) {
        return PolynomialUtilityOutcome::Value(None);
    }
    if !value_mentions(expression, variable) {
        return PolynomialUtilityOutcome::Value(Some(0));
    }

    match expression.view() {
        ExprView::Rational(_) => PolynomialUtilityOutcome::Value(Some(0)),
        ExprView::Symbol(symbol) => {
            PolynomialUtilityOutcome::Value(Some(if symbol == variable { 1 } else { 0 }))
        }
        ExprView::Add(terms) => {
            let mut degree = None;
            for term in terms {
                match degree_in_value(term, variable) {
                    PolynomialUtilityOutcome::Value(term_degree) => {
                        if let Some(term_degree) = term_degree {
                            degree = Some(
                                degree.map_or(term_degree, |current: u32| current.max(term_degree)),
                            );
                        }
                    }
                    PolynomialUtilityOutcome::NotPolynomial => {
                        return PolynomialUtilityOutcome::NotPolynomial;
                    }
                    PolynomialUtilityOutcome::Unsupported(reason) => {
                        return PolynomialUtilityOutcome::Unsupported(reason);
                    }
                }
            }
            PolynomialUtilityOutcome::Value(degree)
        }
        ExprView::Mul(factors) => {
            let mut degree = 0u32;
            for factor in factors {
                match degree_in_value(factor, variable) {
                    PolynomialUtilityOutcome::Value(Some(factor_degree)) => {
                        let Some(sum) = degree.checked_add(factor_degree) else {
                            return PolynomialUtilityOutcome::Unsupported(
                                PolynomialUtilityUnsupported::DegreeOverflow,
                            );
                        };
                        degree = sum;
                    }
                    PolynomialUtilityOutcome::Value(None) => {
                        return PolynomialUtilityOutcome::Value(None);
                    }
                    PolynomialUtilityOutcome::NotPolynomial => {
                        return PolynomialUtilityOutcome::NotPolynomial;
                    }
                    PolynomialUtilityOutcome::Unsupported(reason) => {
                        return PolynomialUtilityOutcome::Unsupported(reason);
                    }
                }
            }
            PolynomialUtilityOutcome::Value(Some(degree))
        }
        ExprView::Pow { base, exponent } => {
            if exponent.is_negative() {
                return PolynomialUtilityOutcome::NotPolynomial;
            }
            if exponent.is_zero() {
                return PolynomialUtilityOutcome::Value(Some(0));
            }
            let power = match exponent.to_u32() {
                Some(power) => power,
                None => {
                    return PolynomialUtilityOutcome::Unsupported(
                        PolynomialUtilityUnsupported::DegreeOverflow,
                    );
                }
            };
            match degree_in_value(base, variable) {
                PolynomialUtilityOutcome::Value(None) => PolynomialUtilityOutcome::Value(None),
                PolynomialUtilityOutcome::Value(Some(base_degree)) => {
                    let Some(degree) = base_degree.checked_mul(power) else {
                        return PolynomialUtilityOutcome::Unsupported(
                            PolynomialUtilityUnsupported::DegreeOverflow,
                        );
                    };
                    PolynomialUtilityOutcome::Value(Some(degree))
                }
                PolynomialUtilityOutcome::NotPolynomial => PolynomialUtilityOutcome::NotPolynomial,
                PolynomialUtilityOutcome::Unsupported(reason) => {
                    PolynomialUtilityOutcome::Unsupported(reason)
                }
            }
        }
        ExprView::Function { .. } => PolynomialUtilityOutcome::NotPolynomial,
        ExprView::RationalPow { .. } => PolynomialUtilityOutcome::NotPolynomial,
    }
}

fn coefficients_up_to(
    expression: &Expr,
    variable: &Symbol,
    maximum_degree: u32,
) -> PolynomialUtilityOutcome<BTreeMap<u32, Expr>> {
    match degree_in_value(expression, variable) {
        PolynomialUtilityOutcome::Value(_) => {}
        PolynomialUtilityOutcome::NotPolynomial => {
            return PolynomialUtilityOutcome::NotPolynomial;
        }
        PolynomialUtilityOutcome::Unsupported(reason) => {
            return PolynomialUtilityOutcome::Unsupported(reason);
        }
    }
    if domain_condition_mentions(expression, variable) {
        return PolynomialUtilityOutcome::Unsupported(
            PolynomialUtilityUnsupported::DomainConditionDependsOnVariable,
        );
    }
    if is_exact_zero(expression) {
        return PolynomialUtilityOutcome::Value(BTreeMap::new());
    }
    if !value_mentions(expression, variable) {
        return PolynomialUtilityOutcome::Value(BTreeMap::from([(0, expression.clone())]));
    }

    match expression.view() {
        ExprView::Rational(value) => {
            let coefficients = if value.is_zero() {
                BTreeMap::new()
            } else {
                BTreeMap::from([(0, expression.clone())])
            };
            PolynomialUtilityOutcome::Value(coefficients)
        }
        ExprView::Symbol(symbol) => {
            if symbol == variable {
                if maximum_degree >= 1 {
                    PolynomialUtilityOutcome::Value(BTreeMap::from([(1, Expr::integer(1))]))
                } else {
                    PolynomialUtilityOutcome::Value(BTreeMap::new())
                }
            } else {
                PolynomialUtilityOutcome::Value(BTreeMap::from([(0, expression.clone())]))
            }
        }
        ExprView::Add(terms) => {
            let mut result = BTreeMap::new();
            for term in terms {
                match coefficients_up_to(term, variable, maximum_degree) {
                    PolynomialUtilityOutcome::Value(coefficients) => {
                        add_expression_maps(&mut result, coefficients);
                    }
                    PolynomialUtilityOutcome::NotPolynomial => {
                        return PolynomialUtilityOutcome::NotPolynomial;
                    }
                    PolynomialUtilityOutcome::Unsupported(reason) => {
                        return PolynomialUtilityOutcome::Unsupported(reason);
                    }
                }
            }
            PolynomialUtilityOutcome::Value(result)
        }
        ExprView::Mul(factors) => {
            let mut result = BTreeMap::from([(0, Expr::integer(1))]);
            for factor in factors {
                match coefficients_up_to(factor, variable, maximum_degree) {
                    PolynomialUtilityOutcome::Value(coefficients) => {
                        result = multiply_expression_maps(&result, &coefficients, maximum_degree);
                    }
                    PolynomialUtilityOutcome::NotPolynomial => {
                        return PolynomialUtilityOutcome::NotPolynomial;
                    }
                    PolynomialUtilityOutcome::Unsupported(reason) => {
                        return PolynomialUtilityOutcome::Unsupported(reason);
                    }
                }
            }
            PolynomialUtilityOutcome::Value(result)
        }
        ExprView::Pow { base, exponent } => {
            if exponent.is_negative() {
                return PolynomialUtilityOutcome::NotPolynomial;
            }
            let base = match coefficients_up_to(base, variable, maximum_degree) {
                PolynomialUtilityOutcome::Value(coefficients) => coefficients,
                PolynomialUtilityOutcome::NotPolynomial => {
                    return PolynomialUtilityOutcome::NotPolynomial;
                }
                PolynomialUtilityOutcome::Unsupported(reason) => {
                    return PolynomialUtilityOutcome::Unsupported(reason);
                }
            };
            PolynomialUtilityOutcome::Value(power_expression_map(&base, exponent, maximum_degree))
        }
        ExprView::Function { .. } => PolynomialUtilityOutcome::NotPolynomial,
        ExprView::RationalPow { .. } => PolynomialUtilityOutcome::NotPolynomial,
    }
}

fn power_expression_map(
    base: &BTreeMap<u32, Expr>,
    exponent: &BigInt,
    maximum_degree: u32,
) -> BTreeMap<u32, Expr> {
    let mut remaining = exponent.clone();
    let mut result = BTreeMap::from([(0, Expr::integer(1))]);
    let mut power = base.clone();
    while !remaining.is_zero() {
        if (&remaining % 2u8) == BigInt::one() {
            result = multiply_expression_maps(&result, &power, maximum_degree);
        }
        remaining >>= 1;
        if !remaining.is_zero() {
            power = multiply_expression_maps(&power, &power, maximum_degree);
        }
    }
    result
}

fn multiply_expression_maps(
    left: &BTreeMap<u32, Expr>,
    right: &BTreeMap<u32, Expr>,
    maximum_degree: u32,
) -> BTreeMap<u32, Expr> {
    let mut result = BTreeMap::new();
    for (left_degree, left_coefficient) in left {
        for (right_degree, right_coefficient) in right {
            let Some(degree) = left_degree.checked_add(*right_degree) else {
                continue;
            };
            if degree > maximum_degree {
                continue;
            }
            add_expression_coefficient(
                &mut result,
                degree,
                Expr::mul([left_coefficient.clone(), right_coefficient.clone()]),
            );
        }
    }
    result
}

fn add_expression_maps(destination: &mut BTreeMap<u32, Expr>, source: BTreeMap<u32, Expr>) {
    for (degree, coefficient) in source {
        add_expression_coefficient(destination, degree, coefficient);
    }
}

fn add_expression_coefficient(
    coefficients: &mut BTreeMap<u32, Expr>,
    degree: u32,
    coefficient: Expr,
) {
    let combined = match coefficients.remove(&degree) {
        Some(previous) => Expr::add([previous, coefficient]),
        None => coefficient,
    };
    if !is_exact_zero(&combined) {
        coefficients.insert(degree, combined);
    }
}

fn field_coefficients(
    expression: &Expr,
    variable: &Symbol,
    degree: Option<u32>,
) -> Result<PolynomialUtilityOutcome<BTreeMap<u32, RationalFunction>>, PolynomialUtilityError> {
    let Some(degree) = degree else {
        return Ok(PolynomialUtilityOutcome::Value(BTreeMap::new()));
    };
    let coefficients = match coefficients_up_to(expression, variable, degree) {
        PolynomialUtilityOutcome::Value(coefficients) => coefficients,
        PolynomialUtilityOutcome::NotPolynomial => {
            return Ok(PolynomialUtilityOutcome::NotPolynomial);
        }
        PolynomialUtilityOutcome::Unsupported(reason) => {
            return Ok(PolynomialUtilityOutcome::Unsupported(reason));
        }
    };
    let mut field = BTreeMap::new();
    for (degree, coefficient) in coefficients {
        match RationalFunction::from_expr_algebraic(&coefficient) {
            Ok(value) if !value.is_zero() => {
                field.insert(degree, value);
            }
            Ok(_) => {}
            Err(RationalFunctionError::UnsupportedExpression(_)) => {
                return Ok(PolynomialUtilityOutcome::Unsupported(
                    PolynomialUtilityUnsupported::CoefficientDomain,
                ));
            }
            Err(RationalFunctionError::ExponentOverflow)
            | Err(RationalFunctionError::Polynomial(PolynomialError::ExponentOverflow)) => {
                return Ok(PolynomialUtilityOutcome::Unsupported(
                    PolynomialUtilityUnsupported::DegreeOverflow,
                ));
            }
            Err(error) => return Err(PolynomialUtilityError::RationalFunction(error)),
        }
    }
    Ok(PolynomialUtilityOutcome::Value(field))
}

fn add_field_coefficient(
    coefficients: &mut BTreeMap<u32, RationalFunction>,
    degree: u32,
    value: RationalFunction,
) -> Result<(), PolynomialUtilityError> {
    let combined = match coefficients.remove(&degree) {
        Some(previous) => previous.add(&value)?,
        None => value,
    };
    if !combined.is_zero() {
        coefficients.insert(degree, combined);
    }
    Ok(())
}

fn reconstructs_exactly(
    dividend: &BTreeMap<u32, RationalFunction>,
    divisor: &BTreeMap<u32, RationalFunction>,
    quotient: &BTreeMap<u32, RationalFunction>,
    remainder: &BTreeMap<u32, RationalFunction>,
) -> Result<bool, PolynomialUtilityError> {
    let mut reconstructed = BTreeMap::new();
    for (quotient_degree, quotient_coefficient) in quotient {
        for (divisor_degree, divisor_coefficient) in divisor {
            let Some(degree) = quotient_degree.checked_add(*divisor_degree) else {
                return Ok(false);
            };
            let coefficient = quotient_coefficient.mul(divisor_coefficient)?;
            add_field_coefficient(&mut reconstructed, degree, coefficient)?;
        }
    }
    for (degree, coefficient) in remainder {
        add_field_coefficient(&mut reconstructed, *degree, coefficient.clone())?;
    }
    Ok(&reconstructed == dividend)
}

fn field_polynomial_to_expr(
    coefficients: &BTreeMap<u32, RationalFunction>,
    variable: &Symbol,
) -> Result<Expr, PolynomialUtilityError> {
    let variable = Expr::symbol(variable.name());
    let mut terms = Vec::with_capacity(coefficients.len());
    for (degree, coefficient) in coefficients {
        let coefficient = coefficient.to_expr()?;
        if *degree == 0 {
            terms.push(coefficient);
        } else {
            let power = Expr::pow(variable.clone(), BigInt::from(*degree))?;
            terms.push(Expr::mul([coefficient, power]));
        }
    }
    Ok(Expr::add(terms))
}

#[allow(clippy::mutable_key_type)] // Expr's OnceLock hash is derived; Eq and Hash ignore its cache state.
fn value_mentions(expression: &Expr, variable: &Symbol) -> bool {
    let mut pending = vec![expression];
    let mut visited = HashSet::new();
    while let Some(expression) = pending.pop() {
        if !visited.insert(expression.clone()) {
            continue;
        }
        if matches!(expression.view(), ExprView::Symbol(symbol) if symbol == variable) {
            return true;
        }
        pending.extend(expression.children());
    }
    false
}

fn domain_condition_mentions(expression: &Expr, variable: &Symbol) -> bool {
    expression
        .domain_conditions()
        .iter()
        .any(|condition| match condition {
            DomainCondition::NonZero(value) => value.contains_symbol(variable),
            DomainCondition::Predicate { args, .. } => args
                .iter()
                .any(|argument| argument.contains_symbol(variable)),
        })
}

fn is_exact_zero(expression: &Expr) -> bool {
    matches!(expression.view(), ExprView::Rational(value) if value.is_zero())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn x_expr() -> Expr {
        Expr::symbol("x")
    }

    fn y_expr() -> Expr {
        Expr::symbol("y")
    }

    fn poly_sum(terms: impl IntoIterator<Item = Expr>) -> Expr {
        Expr::add(terms)
    }

    fn term(coefficient: i64, powers: &[(&str, u32)]) -> Expr {
        if coefficient == 0 {
            return Expr::integer(0);
        }
        let mut factors = vec![Expr::integer(coefficient)];
        for (symbol, degree) in powers {
            if *degree == 0 {
                continue;
            } else if *degree == 1 {
                factors.push(Expr::symbol(symbol));
            } else {
                factors.push(
                    Expr::pow(Expr::symbol(symbol), BigInt::from(*degree))
                        .expect("nonnegative symbol power"),
                );
            }
        }
        Expr::mul(factors)
    }

    fn expected_polynomial(coefficients: &[i64]) -> Polynomial {
        let expression = poly_sum(
            coefficients
                .iter()
                .enumerate()
                .filter(|(_, coefficient)| **coefficient != 0)
                .map(|(degree, coefficient)| term(*coefficient, &[("x", degree as u32)])),
        );
        Polynomial::from_expr(&expression).expect("rational polynomial")
    }

    #[test]
    fn all_variable_and_selected_variable_queries_are_distinct() {
        let x = Symbol::new("x");
        let expression = poly_sum([Expr::apply("Sin", [y_expr()]), x_expr()]);
        assert_eq!(
            polynomial_in_variable(&expression, &x),
            PolynomialUtilityOutcome::Value(Some(1)),
        );
        assert_eq!(
            polynomial_q(&expression),
            PolynomialUtilityOutcome::Value(false),
        );
        assert_eq!(
            polynomial_q_in(&expression, &x),
            PolynomialUtilityOutcome::Value(true),
        );
        assert_eq!(
            polynomial_q_in_degree_at_most(&expression, &x, 0),
            PolynomialUtilityOutcome::Value(false),
        );
        assert_eq!(
            polynomial_q_in(&Expr::apply("Sin", [x_expr()]), &x),
            PolynomialUtilityOutcome::Value(false),
        );
    }

    #[test]
    fn zero_constants_rational_coefficients_and_total_degree_are_exact() {
        let x = Symbol::new("x");
        assert_eq!(
            polynomial_in_all_variables(&Expr::integer(0)),
            PolynomialUtilityOutcome::Value(None),
        );
        assert_eq!(
            polynomial_q_in_degree_at_most(&Expr::integer(0), &x, 0),
            PolynomialUtilityOutcome::Value(true),
        );
        assert_eq!(
            polynomial_in_all_variables(&Expr::rational(1, 3).expect("rational")),
            PolynomialUtilityOutcome::Value(Some(0)),
        );
        let xy = Expr::mul([x_expr(), y_expr()]);
        assert_eq!(
            polynomial_in_all_variables(&poly_sum([xy, Expr::integer(1)])),
            PolynomialUtilityOutcome::Value(Some(2)),
        );
    }

    #[test]
    fn coefficient_extraction_handles_multivariate_rational_and_missing_powers() {
        let x = Symbol::new("x");
        let expression = poly_sum([
            Expr::mul([
                Expr::rational(2, 3).expect("rational coefficient"),
                Expr::pow(x_expr(), 2).expect("square"),
                y_expr(),
            ]),
            Expr::mul([Expr::integer(3), x_expr(), y_expr()]),
            Expr::pow(y_expr(), 2).expect("square"),
        ]);
        assert_eq!(
            coefficient_in_variable(&expression, &x, 2),
            PolynomialUtilityOutcome::Value(Expr::mul([
                Expr::rational(2, 3).expect("rational"),
                y_expr()
            ]),),
        );
        assert_eq!(
            coefficient_in_variable(&expression, &x, 1),
            PolynomialUtilityOutcome::Value(Expr::mul([Expr::integer(3), y_expr()])),
        );
        assert_eq!(
            coefficient_in_variable(&expression, &x, 8),
            PolynomialUtilityOutcome::Value(Expr::integer(0)),
        );
        assert_eq!(
            leading_coefficient_in_variable(&expression, &x),
            PolynomialUtilityOutcome::Value(Expr::mul([
                Expr::rational(2, 3).expect("rational"),
                y_expr()
            ]),),
        );
    }

    #[test]
    fn coefficient_extraction_is_truncated_for_large_powers() {
        let expression = Expr::pow(
            Expr::add([x_expr(), Expr::integer(1)]),
            BigInt::from(1_000_000),
        )
        .expect("positive power");
        assert_eq!(
            coefficient_in_variable(&expression, &Symbol::new("x"), 0),
            PolynomialUtilityOutcome::Value(Expr::integer(1)),
        );
        assert_eq!(
            coefficient_in_variable(&expression, &Symbol::new("x"), 1),
            PolynomialUtilityOutcome::Value(Expr::integer(1_000_000)),
        );
    }

    #[test]
    fn rubi_coefficient_helper_extracts_symbolic_coefficient() {
        // Rubi's Coeff[expr_,form_] definition is cited at
        // IntegrationUtilityFunctions.m:1246 in the local inventory.
        let x = Expr::symbol("x");
        let a = Expr::symbol("a");
        let b = Expr::symbol("b");
        let expression = Expr::pow(Expr::add([a.clone(), Expr::mul([b.clone(), x.clone()])]), 3)
            .expect("positive power");
        assert_eq!(
            coefficient_of_form(&expression, &x),
            PolynomialUtilityOutcome::Value(Expr::mul([
                Expr::integer(3),
                Expr::pow(a, 2).expect("square"),
                b,
            ])),
        );
        assert_eq!(
            coefficient_of_form(&expression, &Expr::apply("Sin", [x])),
            PolynomialUtilityOutcome::Unsupported(PolynomialUtilityUnsupported::CoefficientForm,),
        );
    }

    #[test]
    fn nonpolynomial_and_selected_variable_domain_conditions_are_explicit() {
        let x = Symbol::new("x");
        let inverse = Expr::pow(x_expr(), -1).expect("symbolic inverse");
        assert_eq!(
            polynomial_in_variable(&inverse, &x),
            PolynomialUtilityOutcome::NotPolynomial,
        );
        assert_eq!(
            coefficient_in_variable(&inverse, &x, 0),
            PolynomialUtilityOutcome::NotPolynomial,
        );
        let guarded_constant = Expr::pow(x_expr(), 0).expect("guarded identity");
        assert_eq!(
            polynomial_in_variable(&guarded_constant, &x),
            PolynomialUtilityOutcome::Unsupported(
                PolynomialUtilityUnsupported::DomainConditionDependsOnVariable,
            ),
        );
    }

    #[test]
    fn exact_univariate_division_reconstructs_and_bounds_remainder() {
        let x = Symbol::new("x");
        let dividend = poly_sum([term(1, &[("x", 3)]), term(2, &[("x", 1)]), Expr::integer(3)]);
        let divisor = poly_sum([term(1, &[("x", 2)]), Expr::integer(1)]);
        let PolynomialUtilityOutcome::Value(division) =
            polynomial_quotient_remainder(&dividend, &divisor, &x).expect("division")
        else {
            panic!("expected complete polynomial division");
        };
        assert_eq!(
            Polynomial::from_expr(division.quotient()).expect("Q[x] quotient"),
            expected_polynomial(&[0, 1]),
        );
        assert_eq!(
            Polynomial::from_expr(division.remainder()).expect("Q[x] remainder"),
            expected_polynomial(&[3, 1]),
        );
        assert_eq!(
            polynomial_in_variable(division.remainder(), &x),
            PolynomialUtilityOutcome::Value(Some(1)),
        );
        let q = Polynomial::from_expr(division.quotient()).expect("quotient polynomial");
        let g = Polynomial::from_expr(&divisor).expect("divisor polynomial");
        let r = Polynomial::from_expr(division.remainder()).expect("remainder polynomial");
        let f = Polynomial::from_expr(&dividend).expect("dividend polynomial");
        assert_eq!(q.mul(&g).expect("product") + r, f);
        assert_eq!(
            polynomial_quotient(&dividend, &divisor, &x).expect("quotient operation"),
            PolynomialUtilityOutcome::Value(division.quotient().clone()),
        );
        assert_eq!(
            polynomial_remainder(&dividend, &divisor, &x).expect("remainder operation"),
            PolynomialUtilityOutcome::Value(division.remainder().clone()),
        );
    }

    #[test]
    fn zero_and_constant_division_have_exact_remainders() {
        let x = Symbol::new("x");
        let zero_division = polynomial_quotient_remainder(&Expr::integer(0), &Expr::integer(2), &x)
            .expect("zero dividend division");
        let PolynomialUtilityOutcome::Value(zero_division) = zero_division else {
            panic!("expected zero polynomial division");
        };
        assert_eq!(zero_division.quotient(), &Expr::integer(0));
        assert_eq!(zero_division.remainder(), &Expr::integer(0));

        let dividend = Expr::add([x_expr(), Expr::integer(1)]);
        let division = polynomial_quotient_remainder(&dividend, &Expr::integer(2), &x)
            .expect("constant divisor division");
        let PolynomialUtilityOutcome::Value(division) = division else {
            panic!("expected constant divisor division");
        };
        assert_eq!(
            Polynomial::from_expr(division.quotient()).expect("rational quotient"),
            Polynomial::from_expr(&Expr::add([
                Expr::mul([Expr::rational(1, 2).expect("half"), x_expr()]),
                Expr::rational(1, 2).expect("half"),
            ]))
            .expect("expected rational quotient"),
        );
        assert_eq!(division.remainder(), &Expr::integer(0));
    }

    #[test]
    fn multivariate_division_uses_rational_function_coefficients_and_guards() {
        let x = Symbol::new("x");
        let dividend = poly_sum([
            term(1, &[("x", 2)]),
            term(1, &[("x", 1), ("y", 1)]),
            Expr::integer(1),
        ]);
        let divisor = poly_sum([term(1, &[("x", 1), ("y", 1)]), Expr::integer(1)]);
        let PolynomialUtilityOutcome::Value(division) =
            polynomial_quotient_remainder(&dividend, &divisor, &x).expect("division")
        else {
            panic!("expected rational-function coefficient division");
        };
        let quotient = RationalFunction::from_expr_algebraic(division.quotient())
            .expect("rational-function quotient");
        let remainder = RationalFunction::from_expr_algebraic(division.remainder())
            .expect("rational-function remainder");
        let expected_q = RationalFunction::from_expr_algebraic(&poly_sum([
            Expr::mul([Expr::pow(y_expr(), -1).expect("inverse y"), x_expr()]),
            Expr::integer(1),
            Expr::mul([
                Expr::integer(-1),
                Expr::pow(y_expr(), -2).expect("inverse square"),
            ]),
        ]))
        .expect("expected quotient");
        let expected_r = RationalFunction::from_expr_algebraic(
            &Expr::pow(y_expr(), -2).expect("inverse square"),
        )
        .expect("expected remainder");
        assert_eq!(quotient, expected_q);
        assert_eq!(remainder, expected_r);
        assert!(division.quotient().domain_conditions().iter().any(
            |condition| matches!(condition, DomainCondition::NonZero(value) if value == &y_expr())
        ));
        let quotient_times_divisor = quotient
            .mul(&RationalFunction::from_expr_algebraic(&divisor).expect("divisor field value"))
            .expect("multiply");
        assert_eq!(
            quotient_times_divisor
                .add(&remainder)
                .expect("add remainder"),
            RationalFunction::from_expr_algebraic(&dividend).expect("dividend field value"),
        );
        assert_eq!(
            polynomial_in_variable(division.remainder(), &x),
            PolynomialUtilityOutcome::Value(Some(0)),
        );
    }

    #[test]
    fn division_rejects_zero_divisors_nonpolynomials_and_other_coefficient_fields() {
        let x = Symbol::new("x");
        assert_eq!(
            polynomial_quotient_remainder(&x_expr(), &Expr::integer(0), &x),
            Err(PolynomialUtilityError::DivisionByZero),
        );
        assert_eq!(
            polynomial_quotient_remainder(
                &Expr::pow(x_expr(), -1).expect("inverse"),
                &Expr::integer(1),
                &x,
            )
            .expect("non-polynomial outcome"),
            PolynomialUtilityOutcome::NotPolynomial,
        );
        let function_coefficient = Expr::mul([Expr::apply("Sin", [y_expr()]), x_expr()]);
        assert_eq!(
            polynomial_quotient_remainder(
                &function_coefficient,
                &Expr::add([x_expr(), Expr::integer(1)]),
                &x,
            )
            .expect("unsupported coefficient outcome"),
            PolynomialUtilityOutcome::Unsupported(PolynomialUtilityUnsupported::CoefficientDomain,),
        );
    }

    #[test]
    fn rubi_polyq_and_binomial_quotient_remainder_cases_evaluate_exactly() {
        // The Rubi inventory cites PolyQ[P,x] in P(x)^p.m:13 and the
        // quotient/remainder form in 1.1.3.7 P(x) (a+b x^n)^p.m:13.
        // Instantiate P=x^3+2x+3, a=b=1, and n=2 (so the scale is 1).
        let x = Symbol::new("x");
        let polynomial = poly_sum([term(1, &[("x", 3)]), term(2, &[("x", 1)]), Expr::integer(3)]);
        assert_eq!(
            polynomial_q_in(&polynomial, &x),
            PolynomialUtilityOutcome::Value(true),
        );
        let binomial = poly_sum([term(1, &[("x", 2)]), Expr::integer(1)]);
        let PolynomialUtilityOutcome::Value(division) =
            polynomial_quotient_remainder(&polynomial, &binomial, &x).expect("Rubi division")
        else {
            panic!("expected Rubi polynomial quotient and remainder");
        };
        assert_eq!(
            Polynomial::from_expr(division.quotient()).expect("Rubi quotient"),
            expected_polynomial(&[0, 1]),
        );
        assert_eq!(
            Polynomial::from_expr(division.remainder()).expect("Rubi remainder"),
            expected_polynomial(&[3, 1]),
        );
        assert_eq!(
            polynomial_quotient(&polynomial, &binomial, &x).expect("Rubi quotient API"),
            PolynomialUtilityOutcome::Value(division.quotient().clone()),
        );
        assert_eq!(
            polynomial_remainder(&polynomial, &binomial, &x).expect("Rubi remainder API"),
            PolynomialUtilityOutcome::Value(division.remainder().clone()),
        );

        // The quadratic-rule inventory also cites PolynomialRemainder[Px,x,x].
        assert_eq!(
            polynomial_remainder(&polynomial, &x_expr(), &x).expect("remainder by x"),
            PolynomialUtilityOutcome::Value(Expr::integer(3)),
        );
    }
}
