//! Exact scalar queries and power constructors shared by rule actions.

use std::cmp::Ordering;

use num_rational::BigRational;
use num_traits::{One, ToPrimitive, Zero};
use symrs::math::{Assumptions, Predicate, PredicateDecision};
use symrs_core::{Expr, ExprView, Symbol};

use super::shape::ratio;
use crate::RuleInput;

pub(super) fn integer_exponent(input: &RuleInput<'_>, binding: &str) -> Option<i64> {
    let value = input.binding(binding).as_rational()?;
    value.is_integer().then(|| value.numer().to_i64()).flatten()
}

pub(super) fn monomial_exponent(expression: &Expr, variable: &Symbol) -> Option<i64> {
    match expression.view() {
        ExprView::Rational(value) if value.is_one() => Some(0),
        ExprView::Symbol(symbol) if symbol == variable => Some(1),
        ExprView::Pow { base, exponent } if base.as_symbol() == Some(variable) => exponent.to_i64(),
        _ => None,
    }
}

pub(super) fn expression_is_zero(expression: &Expr) -> bool {
    expression.as_rational().is_some_and(Zero::is_zero)
}

pub(super) fn exact_power(base: &Expr, exponent: &BigRational) -> Option<Expr> {
    if exponent.is_zero() {
        Some(Expr::integer(1))
    } else {
        Expr::pow_rational(base.clone(), exponent.clone()).ok()
    }
}

pub(super) fn power_primitive(base: &Expr, exponent: &BigRational) -> Option<Expr> {
    let next = exponent + BigRational::one();
    if next.is_zero() {
        Some(Expr::log_abs(base.clone()))
    } else {
        ratio(
            exact_power(base, &next)?,
            Expr::from_normalized_rational(next),
        )
    }
}

pub(super) fn exact_sign(expression: &Expr) -> Option<Ordering> {
    if let Some(value) = expression.as_rational() {
        return Some(value.cmp(&BigRational::zero()));
    }
    let assumptions = Assumptions::new();
    [
        (Predicate::positive(expression.clone()), Ordering::Greater),
        (Predicate::negative(expression.clone()), Ordering::Less),
        (
            Predicate::equal(expression.clone(), Expr::integer(0)),
            Ordering::Equal,
        ),
    ]
    .into_iter()
    .find_map(|(predicate, sign)| {
        (assumptions.decide(&predicate) == PredicateDecision::True).then_some(sign)
    })
}

pub(super) fn binomial_coefficient(n: i64, k: i64) -> i64 {
    // Callers bound `n`; the intermediate product stays within `i64`.
    (1..=k.min(n - k)).fold(1, |choose, i| choose * (n + 1 - i) / i)
}
