//! For a candidate h(g), prove the remaining factors equal c·Dg, with Dc = 0.

use num_bigint::BigInt;
use num_integer::Integer;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs_core::check_cancelled;

use crate::math::{REAL_POSITIVE_DOMAIN_PREDICATE, differentiate};
use crate::{DomainCondition, Expr, ExprView, Symbol};

pub(super) fn apply<'a>(
    outer: &Expr,
    mut rest: impl Iterator<Item = &'a Expr>,
    variable: &Symbol,
) -> Option<Expr> {
    let inner = match outer.view() {
        ExprView::Symbol(symbol) if symbol == variable => outer,
        ExprView::Pow { base, .. } | ExprView::RationalPow { base, .. } => base,
        ExprView::Function {
            args: [argument], ..
        } => argument,
        _ => return None,
    };
    if inner.as_symbol() == Some(variable) {
        // Products with only one active factor handle their scalar separately.
        return rest.next().is_none().then(|| primitive(outer, inner))?;
    }
    let value = primitive(outer, inner)?;
    pull_back(inner, rest, variable, || Some(value))
}

pub(super) fn pull_back<'a>(
    inner: &Expr,
    rest: impl Iterator<Item = &'a Expr>,
    variable: &Symbol,
    primitive: impl FnOnce() -> Option<Expr>,
) -> Option<Expr> {
    let derivative = differentiate(inner, variable).ok()?;
    if derivative.is_zero() {
        return None;
    }
    let mut scale = constant_ratio(rest, &derivative.without_conditions(), variable)?;
    let value = primitive()?;
    let result = if scale.is_empty() {
        value
    } else {
        scale.push(value);
        Expr::mul(scale)
    };
    Some(result.with_conditions(derivative.domain_conditions().iter().cloned()))
}

// Merge canonical products rather than dividing by Dg. Matching factors
// cancel as a proof step, including at their zeros; only unmatched constants
// can introduce a nonzero guard. In particular x exp(x²) is valid at x = 0.
fn constant_ratio<'a>(
    numerator: impl Iterator<Item = &'a Expr>,
    derivative: &Expr,
    variable: &Symbol,
) -> Option<Vec<Expr>> {
    let denominator = match derivative.view() {
        ExprView::Mul(factors) => factors,
        ExprView::Rational(one) if one.is_one() => &[],
        _ => std::slice::from_ref(derivative),
    };
    let mut quotient = Vec::new();
    let mut bottom = denominator.iter().peekable();
    for factor in numerator {
        check_cancelled().ok()?;
        let value = factor.without_conditions();
        while let Some(next) = bottom.next_if(|next| *next < &value) {
            check_cancelled().ok()?;
            quotient.push(Expr::pow(constant(next, variable)?, -1).ok()?);
        }
        if bottom.next_if_eq(&&value).is_none() {
            quotient.push(constant(factor, variable)?);
        }
    }
    for next in bottom {
        check_cancelled().ok()?;
        quotient.push(Expr::pow(constant(next, variable)?, -1).ok()?);
    }
    Some(quotient)
}

pub(super) fn constant(expr: &Expr, variable: &Symbol) -> Option<Expr> {
    match expr.view() {
        ExprView::Rational(_) => return Some(expr.clone()),
        ExprView::Symbol(symbol) => return (symbol != variable).then(|| expr.clone()),
        _ => {}
    }
    if expr.contains_symbol(variable) {
        return None;
    }
    if expr.is_unguarded_polynomial() {
        return Some(expr.clone());
    }
    // Even a zero derivative may add a domain, as for log(y) w.r.t. x.
    let zero = differentiate(expr, variable).ok()?;
    zero.is_zero()
        .then(|| expr.with_conditions(zero.domain_conditions().iter().cloned()))
}

fn primitive(outer: &Expr, inner: &Expr) -> Option<Expr> {
    let u = inner.clone();
    match outer.view() {
        ExprView::Symbol(_) => Some(Expr::mul([
            Expr::rational(1, 2).ok()?,
            Expr::pow(u, 2).ok()?,
        ])),
        ExprView::Pow { exponent, .. } => integer_power(u, exponent),
        ExprView::RationalPow { exponent, .. } => rational_power(u, exponent),
        ExprView::Function { function, .. } => unary(function.name(), u),
        _ => None,
    }
}

pub(super) fn integer_power(u: Expr, exponent: &BigInt) -> Option<Expr> {
    let degree = exponent + 1u8;
    if degree.is_zero() {
        return Some(Expr::log_abs(u));
    }
    Some(Expr::rational(1, degree.clone()).ok()? * Expr::pow(u, degree).ok()?)
}

fn rational_power(u: Expr, exponent: &BigRational) -> Option<Expr> {
    let degree = exponent + BigRational::one();
    let value = Expr::mul([
        Expr::from_normalized_rational(degree.recip()),
        Expr::pow_rational(u.clone(), degree).ok()?,
    ]);
    // Even-denominator derivatives require the interior of the real domain.
    Some(if exponent.is_negative() || exponent.denom().is_even() {
        value.with_domain_condition(DomainCondition::NonZero(u))
    } else {
        value
    })
}

fn unary(name: &str, u: Expr) -> Option<Expr> {
    let neg = |value| Expr::mul([Expr::from_i64(-1), value]);
    Some(match name {
        "exp" | "Exp" => Expr::apply("exp", [u]),
        "sin" | "Sin" => neg(Expr::apply("cos", [u])),
        "cos" | "Cos" => Expr::apply("sin", [u]),
        "sinh" | "Sinh" => Expr::apply("cosh", [u]),
        "cosh" | "Cosh" => Expr::apply("sinh", [u]),
        "tan" | "Tan" => neg(Expr::log_abs(Expr::apply("cos", [u]))),
        "cot" | "Cot" => Expr::log_abs(Expr::apply("sin", [u])),
        "tanh" | "Tanh" => Expr::log_abs(Expr::apply("cosh", [u])),
        "coth" | "Coth" => Expr::log_abs(Expr::apply("sinh", [u])),
        "sqrt" => return rational_power(u, &BigRational::new(1.into(), 2.into())),
        "log" | "Log" | "log_abs" => {
            let log = if name == "log_abs" {
                Expr::log_abs(u.clone())
            } else {
                Expr::apply("log", [u.clone()]).with_domain_condition(DomainCondition::predicate(
                    REAL_POSITIVE_DOMAIN_PREDICATE,
                    [u.clone()],
                ))
            };
            Expr::mul([u, Expr::add([log, Expr::from_i64(-1)])])
        }
        _ => return super::inverse::primitive(name, u),
    })
}
