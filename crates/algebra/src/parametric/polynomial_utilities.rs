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
#[path = "polynomial_utilities_tests.rs"]
mod tests;
