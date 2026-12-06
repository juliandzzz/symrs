use std::cmp::Ordering;

use num_rational::BigRational;
use num_traits::Zero;
use symrs_core::{Expr, Symbol, pattern::Pattern};

use super::super::shape::{
    add as pattern_add, affine_named, call, linear_parts_named, literal, mul as pattern_mul, neg,
    power, q, ratio, root, unary,
};
use super::rational_binding;
use crate::{RuleInput, RulePlan};

pub(super) fn sine_linear_pattern(x: &Symbol) -> Pattern {
    reciprocal(pattern_add([
        pattern_mul([
            call("sin", affine_named(x, "p", "q")),
            Pattern::opt_mul_factor("b"),
        ]),
        Pattern::opt_add_term("a"),
    ]))
}

pub(super) fn cosine_linear_pattern(x: &Symbol) -> Pattern {
    reciprocal(pattern_add([
        pattern_mul([
            call("cos", affine_named(x, "p", "q")),
            Pattern::opt_mul_factor("b"),
        ]),
        Pattern::opt_add_term("a"),
    ]))
}

pub(super) fn sine_cosine_pattern(x: &Symbol) -> Pattern {
    reciprocal(pattern_add([
        pattern_mul([
            call("sin", affine_named(x, "p", "q")),
            Pattern::opt_mul_factor("b"),
        ]),
        pattern_mul([
            call("cos", affine_named(x, "p", "q")),
            Pattern::opt_mul_factor("c"),
        ]),
        Pattern::opt_add_term("a"),
    ]))
}

pub(super) fn sin2_offset_pattern(x: &Symbol) -> Pattern {
    reciprocal(pattern_add([
        pattern_mul([
            power(call("sin", affine_named(x, "p", "q")), literal(2)),
            Pattern::opt_mul_factor("b"),
        ]),
        Pattern::opt_add_term("a"),
    ]))
}

pub(super) fn cos2_offset_pattern(x: &Symbol) -> Pattern {
    reciprocal(pattern_add([
        pattern_mul([
            power(call("cos", affine_named(x, "p", "q")), literal(2)),
            Pattern::opt_mul_factor("b"),
        ]),
        Pattern::opt_add_term("a"),
    ]))
}

pub(super) fn sin2_cos2_pattern(x: &Symbol) -> Pattern {
    reciprocal(pattern_add([
        pattern_mul([
            power(call("sin", affine_named(x, "p", "q")), literal(2)),
            Pattern::opt_mul_factor("b"),
        ]),
        pattern_mul([
            power(call("cos", affine_named(x, "p", "q")), literal(2)),
            Pattern::opt_mul_factor("c"),
        ]),
        Pattern::opt_add_term("a"),
    ]))
}

pub(super) fn sine_linear(input: &RuleInput<'_>) -> Option<RulePlan> {
    let a = rational_binding(input, "a")?;
    let b = rational_binding(input, "b")?;
    if a.is_zero() && b.is_zero() {
        return None;
    }
    let (_, slope, t) = half_angle_argument(input)?;
    let delta = &a * &a - &b * &b;
    let primitive = match delta.cmp(&BigRational::zero()) {
        Ordering::Greater => {
            let s = root(rat(&delta));
            let argument = ratio(add([mul([rat(&a), t]), rat(&b)]), s.clone())?;
            ratio(mul([Expr::integer(2), Expr::arctan(argument)]), s)?
        }
        Ordering::Less => {
            let s = root(rat(&-delta));
            let argument = ratio(
                add([mul([rat(&a), t.clone()]), rat(&b), neg(s.clone())]),
                add([mul([rat(&a), t]), rat(&b), s.clone()]),
            )?;
            ratio(Expr::log_abs(argument), s)?
        }
        Ordering::Equal => ratio(Expr::integer(-2), add([mul([rat(&a), t]), rat(&b)]))?,
    };
    Some(RulePlan::new(ratio(primitive, slope)?))
}

pub(super) fn cosine_linear(input: &RuleInput<'_>) -> Option<RulePlan> {
    let a = rational_binding(input, "a")?;
    let b = rational_binding(input, "b")?;
    if a.is_zero() && b.is_zero() {
        return None;
    }
    let (_, slope, t) = half_angle_argument(input)?;
    let delta = &a * &a - &b * &b;
    let amplitude = &a - &b;
    let primitive = match delta.cmp(&BigRational::zero()) {
        Ordering::Greater => {
            let s = root(rat(&delta));
            let argument = ratio(mul([rat(&amplitude), t]), s.clone())?;
            ratio(mul([Expr::integer(2), Expr::arctan(argument)]), s)?
        }
        Ordering::Less => {
            let s = root(rat(&-delta));
            let argument = ratio(
                add([mul([rat(&amplitude), t.clone()]), neg(s.clone())]),
                add([mul([rat(&amplitude), t]), s.clone()]),
            )?;
            ratio(Expr::log_abs(argument), s)?
        }
        Ordering::Equal => {
            if amplitude.is_zero() {
                ratio(t, rat(&a))?
            } else {
                ratio(Expr::integer(-2), mul([rat(&amplitude), t]))?
            }
        }
    };
    Some(RulePlan::new(ratio(primitive, slope)?))
}

pub(super) fn sine_cosine_arctan(input: &RuleInput<'_>) -> Option<RulePlan> {
    let (a, b, c, slope, t) = mixed_parts(input)?;
    let amplitude = &a - &c;
    let delta = discriminant(&a, &b, &c);
    if delta.cmp(&BigRational::zero()) != Ordering::Greater {
        return None;
    }
    let s = root(rat(&delta));
    let argument = ratio(add([mul([rat(&amplitude), t]), rat(&b)]), s.clone())?;
    let primitive = ratio(mul([Expr::integer(2), Expr::arctan(argument)]), s)?;
    Some(RulePlan::new(ratio(primitive, slope)?))
}

pub(super) fn sine_cosine_log(input: &RuleInput<'_>) -> Option<RulePlan> {
    let (a, b, c, slope, t) = mixed_parts(input)?;
    let amplitude = &a - &c;
    let delta = discriminant(&a, &b, &c);
    if delta.cmp(&BigRational::zero()) != Ordering::Less {
        return None;
    }
    let primitive = if amplitude.is_zero() {
        if b.is_zero() {
            return None;
        }
        ratio(
            Expr::log_abs(add([mul([Expr::integer(2), rat(&b), t]), rat(&(&a + &c))])),
            rat(&b),
        )?
    } else {
        let s = root(rat(&-delta));
        let argument = ratio(
            add([mul([rat(&amplitude), t.clone()]), rat(&b), neg(s.clone())]),
            add([mul([rat(&amplitude), t]), rat(&b), s.clone()]),
        )?;
        ratio(Expr::log_abs(argument), s)?
    };
    Some(RulePlan::new(ratio(primitive, slope)?))
}

pub(super) fn sine_cosine_double_root(input: &RuleInput<'_>) -> Option<RulePlan> {
    let (a, b, c, slope, t) = mixed_parts(input)?;
    let amplitude = &a - &c;
    let delta = discriminant(&a, &b, &c);
    if !delta.is_zero() {
        return None;
    }
    let primitive = if amplitude.is_zero() {
        let constant = &a + &c;
        if constant.is_zero() {
            return None;
        }
        ratio(mul([Expr::integer(2), t]), rat(&constant))?
    } else {
        ratio(Expr::integer(-2), add([mul([rat(&amplitude), t]), rat(&b)]))?
    };
    Some(RulePlan::new(ratio(primitive, slope)?))
}

pub(super) fn sin2_offset(input: &RuleInput<'_>) -> Option<RulePlan> {
    let a = rational_binding(input, "a")?;
    let b = rational_binding(input, "b")?;
    let (_, slope, t) = tangent_argument(input)?;
    let primitive = quadratic_primitive(&a, &(&a + &b), &t)?;
    Some(RulePlan::new(ratio(primitive, slope)?))
}

pub(super) fn cos2_offset(input: &RuleInput<'_>) -> Option<RulePlan> {
    let a = rational_binding(input, "a")?;
    let b = rational_binding(input, "b")?;
    let (_, slope, t) = tangent_argument(input)?;
    let primitive = quadratic_primitive(&(&a + &b), &a, &t)?;
    Some(RulePlan::new(ratio(primitive, slope)?))
}

pub(super) fn sin2_cos2(input: &RuleInput<'_>) -> Option<RulePlan> {
    let a = rational_binding(input, "a")?;
    let b = rational_binding(input, "b")?;
    let c = rational_binding(input, "c")?;
    let (_, slope, t) = tangent_argument(input)?;
    let primitive = quadratic_primitive(&(&a + &c), &(&a + &b), &t)?;
    Some(RulePlan::new(ratio(primitive, slope)?))
}

fn mixed_parts(
    input: &RuleInput<'_>,
) -> Option<(BigRational, BigRational, BigRational, Expr, Expr)> {
    let a = rational_binding(input, "a")?;
    let b = rational_binding(input, "b")?;
    let c = rational_binding(input, "c")?;
    let (_, slope, t) = half_angle_argument(input)?;
    Some((a, b, c, slope, t))
}

fn discriminant(a: &BigRational, b: &BigRational, c: &BigRational) -> BigRational {
    a * a - b * b - c * c
}

fn half_angle_argument(input: &RuleInput<'_>) -> Option<(Expr, Expr, Expr)> {
    let (p, qcoef) = linear_parts_named(input, "p", "q")?;
    let u = Expr::add([p.clone(), mul([qcoef.clone(), input.x()])]);
    let t = unary("tan", mul([q(1, 2), u.clone()]));
    Some((u, qcoef.clone(), t))
}

fn tangent_argument(input: &RuleInput<'_>) -> Option<(Expr, Expr, Expr)> {
    let (p, qcoef) = linear_parts_named(input, "p", "q")?;
    let u = Expr::add([p.clone(), mul([qcoef.clone(), input.x()])]);
    let t = unary("tan", u.clone());
    Some((u, qcoef.clone(), t))
}

fn quadratic_primitive(p: &BigRational, q: &BigRational, t: &Expr) -> Option<Expr> {
    let product = p * q;
    match product.cmp(&BigRational::zero()) {
        Ordering::Equal if p.is_zero() => {
            if q.is_zero() {
                return None;
            }
            ratio(Expr::integer(-1), mul([rat(q), t.clone()]))
        }
        Ordering::Equal => ratio(t.clone(), rat(p)),
        Ordering::Greater => {
            let scale = root(rat(&product));
            let argument = mul([t.clone(), root(ratio(rat(q), rat(p))?)]);
            ratio(Expr::arctan(argument), scale)
        }
        Ordering::Less => {
            let scale = root(rat(&-product));
            let argument = ratio(
                add([mul([rat(q), t.clone()]), neg(scale.clone())]),
                add([mul([rat(q), t.clone()]), scale.clone()]),
            )?;
            ratio(Expr::log_abs(argument), mul([Expr::integer(2), scale]))
        }
    }
}

fn reciprocal(pattern: Pattern) -> Pattern {
    power(pattern, literal(-1))
}

fn rat(value: &BigRational) -> Expr {
    Expr::from_normalized_rational(value.clone())
}

fn add(terms: impl IntoIterator<Item = Expr>) -> Expr {
    Expr::add(terms)
}

fn mul(factors: impl IntoIterator<Item = Expr>) -> Expr {
    Expr::mul(factors)
}
