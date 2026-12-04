use std::cmp::Ordering;

use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive};
use symrs_core::ExprView;
pub(super) use symrs_core::{Expr, pattern::Pattern};

use crate::RuleInput;
pub(super) use crate::RulePlan;

pub(super) use super::super::shape::{
    add, call, capture, literal, mul, power, ratio, unary, variable,
};

pub(super) fn unit_exponent(name: &str) -> Pattern {
    Pattern::Optional {
        pattern: Box::new(Pattern::Capture {
            name: name.into(),
            pattern: Box::new(literal(1)),
        }),
        default: Expr::integer(1),
    }
}

pub(super) fn fraction(numerator: i64, denominator: i64) -> Pattern {
    Pattern::Literal(rational(numerator, denominator))
}

pub(super) fn rational(numerator: i64, denominator: i64) -> Expr {
    Expr::rational(numerator, denominator).expect("nonzero literal denominator")
}

pub(super) fn rational_parameters(parameters: &[&Expr]) -> Option<()> {
    parameters
        .iter()
        .all(|expr| expr.as_rational().is_some())
        .then_some(())
}

pub(super) fn bounded_exponents(exponents: &[&Expr]) -> Option<()> {
    exponents
        .iter()
        .all(|expr| expr.as_rational().is_some_and(bounded))
        .then_some(())
}

pub(super) fn raise(base: Expr, exponent: Expr) -> Option<Expr> {
    let exponent = exponent.as_rational()?;
    bounded(exponent).then_some(())?;
    Expr::pow_rational(base, exponent.clone()).ok()
}

pub(super) fn primitive_of_power(base: Expr, exponent: Expr) -> Option<Expr> {
    let exponent = exponent.as_rational()?;
    bounded(exponent).then_some(())?;
    super::super::scalar::power_primitive(&base, exponent)
}

pub(super) fn real_root(value: Expr, degree: Expr) -> Option<Expr> {
    let root = degree.as_rational()?;
    let degree = root.numer().to_i64()?;
    if !root.is_integer() || !(1..=16).contains(&degree) {
        return None;
    }
    let value_is_negative = value.as_rational()?.is_negative();
    if value_is_negative && degree % 2 == 0 {
        return None;
    }
    raise(value, rational(1, degree))
}

pub(super) fn compare(left: Expr, right: Expr) -> Option<Ordering> {
    Some(left.as_rational()?.cmp(right.as_rational()?))
}

pub(super) fn is_integer(value: Expr) -> bool {
    value.as_rational().is_some_and(BigRational::is_integer)
}

pub(super) fn constant_weight(input: &RuleInput<'_>, weight: Expr) -> Option<Expr> {
    input.is_constant(&weight).then_some(weight)
}

pub(super) fn expanded(expression: Expr) -> Option<Expr> {
    let result = expand(&expression)?;
    (result != expression).then_some(result)
}

fn expand(expression: &Expr) -> Option<Expr> {
    match expression.view() {
        ExprView::Add(terms) => terms.iter().map(expand).sum(),
        ExprView::Mul(factors) => factors.iter().try_fold(Expr::integer(1), |left, right| {
            distribute(&left, &expand(right)?)
        }),
        ExprView::Pow { base, exponent } => {
            let Some(degree) = exponent.to_u32().filter(|n| (2..=16).contains(n)) else {
                return Some(expression.clone());
            };
            let base = expand(base)?;
            if !matches!(base.view(), ExprView::Add(_)) {
                return Expr::pow(base, degree).ok();
            }
            (1..degree).try_fold(base.clone(), |acc, _| distribute(&acc, &base))
        }
        _ => Some(expression.clone()),
    }
}

fn distribute(left: &Expr, right: &Expr) -> Option<Expr> {
    let left = terms(left);
    let right = terms(right);
    if left.len().saturating_mul(right.len()) > 128 {
        return None;
    }
    Some(Expr::add(left.iter().flat_map(|x| {
        right.iter().map(move |y| Expr::mul([x.clone(), y.clone()]))
    })))
}

fn terms(expression: &Expr) -> &[Expr] {
    match expression.view() {
        ExprView::Add(terms) => terms,
        _ => std::slice::from_ref(expression),
    }
}

fn bounded(exponent: &BigRational) -> bool {
    exponent
        .numer()
        .to_i64()
        .is_some_and(|n| n.unsigned_abs() <= 128)
        && exponent.denom().to_u32().is_some_and(|d| d <= 32)
}
