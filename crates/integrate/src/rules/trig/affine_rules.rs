use symrs_core::{Expr, Symbol, pattern::Pattern};

use super::super::scalar::integer_exponent;
use super::super::shape::{
    affine, affine_named, call, linear_parts, linear_parts_named, mul, neg, pow, power, q, ratio,
    unary, variable,
};
use super::Circular;
use crate::{RuleInput, RulePlan};

pub(super) fn monomial_trig_pattern(x: &Symbol, head: &str) -> Pattern {
    mul([
        power(variable(x), Pattern::opt_pow_exp("m")),
        call(head, affine(x)),
    ])
}

pub(super) fn monomial_trig(input: &RuleInput<'_>, sine: bool) -> Option<RulePlan> {
    let m = integer_exponent(input, "m")?;
    if m < 1 {
        return None;
    }
    let (a, b) = linear_parts(input)?;
    let x = input.x();
    let u = Expr::add([a.clone(), Expr::mul([b.clone(), x.clone()])]);
    let other = if sine {
        unary("cos", u)
    } else {
        unary("sin", u)
    };
    let monomial = pow(x.clone(), m);
    let value = if sine {
        ratio(neg(Expr::mul([monomial.clone(), other.clone()])), b.clone())?
    } else {
        ratio(Expr::mul([monomial.clone(), other.clone()]), b.clone())?
    };
    let (weight, child) = if m == 1 {
        let sign = if sine { 1 } else { -1 };
        (ratio(Expr::integer(sign), b.clone())?, other)
    } else {
        let sign: i64 = if sine { 1 } else { -1 };
        let weight = ratio(Expr::integer(sign.checked_mul(m)?), b.clone())?;
        (weight, Expr::mul([pow(x, m - 1), other]))
    };
    Some(RulePlan::new(value).with_integral(weight, child))
}

pub(super) fn two_arguments(x: &Symbol, first: Circular, second: Circular) -> Pattern {
    mul([
        call(first.name(), affine(x)),
        call(second.name(), affine_named(x, "c", "d")),
    ])
}

pub(super) fn product_to_sum(
    input: &RuleInput<'_>,
    first: Circular,
    second: Circular,
) -> Option<RulePlan> {
    let (a, b) = linear_parts(input)?;
    let (c, d) = linear_parts_named(input, "c", "d")?;
    let x = input.x();
    let sum = Expr::add([
        a.clone(),
        c.clone(),
        Expr::mul([Expr::add([b.clone(), d.clone()]), x.clone()]),
    ]);
    let offset = if a == c {
        Expr::integer(0)
    } else {
        Expr::add([a.clone(), neg(c.clone())])
    };
    let slope = if b == d {
        Expr::integer(0)
    } else {
        Expr::add([b.clone(), neg(d.clone())])
    };
    let difference = Expr::add([offset, Expr::mul([slope, x])]);
    let (harmonic, sum_sign) = match (first, second) {
        (Circular::Sin, Circular::Cos) => (Circular::Sin, 1),
        (Circular::Sin, Circular::Sin) => (Circular::Cos, -1),
        (Circular::Cos, Circular::Cos) => (Circular::Cos, 1),
        _ => unreachable!("product-to-sum rule only registers sine and cosine products"),
    };
    Some(
        RulePlan::new(Expr::integer(0))
            .with_integral(q(sum_sign, 2), harmonic.at(&sum))
            .with_integral(q(1, 2), harmonic.at(&difference)),
    )
}
