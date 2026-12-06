//! Even quartic trinomial descriptors and their guarded reductions.

use std::cmp::Ordering;

use symrs_core::Expr;

use super::super::super::scalar::*;
use super::super::super::shape::*;
use super::support::*;
use crate::{CompiledRule, RuleInput, RulePlan, integ_rule};

fn quartic_trinomial_pair_proportional(input: &RuleInput<'_>) -> Option<RulePlan> {
    let scan = scan_product(input)?;
    let (a, b, c, p, d, e, f, q) = two_quartics(&scan)?;
    let constant = scan.constant()?.clone();
    if Expr::mul([d.clone(), c.clone()]) != Expr::mul([a.clone(), f.clone()])
        || Expr::mul([e.clone(), c.clone()]) != Expr::mul([b.clone(), f.clone()])
    {
        return None;
    }
    let lambda = ratio(f.clone(), c.clone())?;
    if !q.is_integer() && exact_sign(&lambda)? != Ordering::Greater {
        return None;
    }
    let weight = Expr::mul([constant, exact_power(&lambda, q)?]);
    let exponent = p.clone() + q.clone();
    if let Some(power) = integer_value(&exponent)
        && (0..=MAX_INTEGER_EXPONENT).contains(&power)
    {
        let x = input.x();
        let expanded = polynomial_power(
            &[
                a.clone(),
                Expr::integer(0),
                b.clone(),
                Expr::integer(0),
                c.clone(),
            ],
            usize::try_from(power).ok()?,
            POLYNOMIAL_LIMIT,
        )?;
        return Some(RulePlan::new(Expr::mul([
            weight,
            integrate_polynomial(&expanded, &x)?,
        ])));
    }
    let x = input.x();
    let base = Expr::add([
        a.clone(),
        Expr::mul([b.clone(), integer_power(&x, 2)?]),
        Expr::mul([c.clone(), integer_power(&x, 4)?]),
    ]);
    Some(
        RulePlan::new(Expr::integer(0))
            .with_integral(weight, exact_power(&base, &(p.clone() + q.clone()))?),
    )
}

fn quartic_perfect_square_pair(input: &RuleInput<'_>) -> Option<RulePlan> {
    let scan = scan_product(input)?;
    let (a, b, c, p, d, e, q) = quartic_and_quadratic(&scan)?;
    let constant = scan.constant()?.clone();
    let power = integer_value(p)?;
    if power == 0 || power.abs() > 8 || expression_is_zero(c) || !bounded_exponent(q, 64, 8) {
        return None;
    }
    let discriminant = Expr::add([
        integer_power(b, 2)?,
        neg(Expr::mul([Expr::integer(4), a.clone(), c.clone()])),
    ]);
    if discriminant != Expr::integer(0) {
        return None;
    }
    let root = ratio(b.clone(), Expr::mul([Expr::integer(2), c.clone()]))?;
    let x = input.x();
    let first = Expr::add([root, integer_power(&x, 2)?]);
    let second = Expr::add([d.clone(), Expr::mul([e.clone(), integer_power(&x, 2)?])]);
    let integrand = Expr::mul([integer_power(&first, 2 * power)?, exact_power(&second, q)?]);
    Some(
        RulePlan::new(Expr::integer(0))
            .with_integral(Expr::mul([constant, integer_power(c, power)?]), integrand),
    )
}

fn quartic_factor_pair(input: &RuleInput<'_>) -> Option<RulePlan> {
    let scan = scan_product(input)?;
    let (a, b, c, p, d, e, q) = quartic_and_quadratic(&scan)?;
    let constant = scan.constant()?.clone();
    if expression_is_zero(c) || expression_is_zero(d) || expression_is_zero(e) {
        return None;
    }
    if !bounded_exponent(p, 64, 8) || !bounded_exponent(q, 64, 8) {
        return None;
    }
    let relation = Expr::add([
        Expr::mul([c.clone(), integer_power(d, 2)?]),
        neg(Expr::mul([b.clone(), d.clone(), e.clone()])),
        Expr::mul([a.clone(), integer_power(e, 2)?]),
    ]);
    if relation != Expr::integer(0) {
        return None;
    }
    let scale = ratio(c.clone(), e.clone())?;
    if !p.is_integer() && exact_sign(&scale)? != Ordering::Greater {
        return None;
    }
    let x = input.x();
    let first = Expr::add([d.clone(), Expr::mul([e.clone(), integer_power(&x, 2)?])]);
    let second = Expr::add([
        ratio(a.clone(), d.clone())?,
        Expr::mul([scale.clone(), integer_power(&x, 2)?]),
    ]);
    let weight = constant;
    let integrand = Expr::mul([
        exact_power(&first, &(p.clone() + q.clone()))?,
        exact_power(&second, p)?,
    ]);
    Some(RulePlan::new(Expr::integer(0)).with_integral(weight, integrand))
}

fn quartic_derivative_substitution(input: &RuleInput<'_>) -> Option<RulePlan> {
    let scan = scan_product(input)?;
    let (a, b, c, p) = match scan.bases.as_slice() {
        [
            (
                Base::QuarticTrinomial {
                    constant,
                    square,
                    quartic,
                },
                exponent,
            ),
        ] => (constant, square, quartic, exponent),
        _ => return None,
    };
    let degree = scan.degree();
    if !(1..=3).contains(&degree) || !bounded_exponent(p, 64, 8) {
        return None;
    }
    let p0 = coefficient_at(&scan.polynomial, 0);
    let p1 = coefficient_at(&scan.polynomial, 1);
    let p2 = coefficient_at(&scan.polynomial, 2);
    let p3 = coefficient_at(&scan.polynomial, 3);
    if !expression_is_zero(&p0) || !expression_is_zero(&p2) {
        return None;
    }
    let derivative_linear = Expr::mul([Expr::integer(2), b.clone()]);
    let derivative_cubic = Expr::mul([Expr::integer(4), c.clone()]);
    let scale = if !expression_is_zero(&p1) {
        ratio(p1.clone(), derivative_linear.clone())?
    } else {
        ratio(p3.clone(), derivative_cubic.clone())?
    };
    if p1 != Expr::mul([scale.clone(), derivative_linear])
        || p3 != Expr::mul([scale.clone(), derivative_cubic])
    {
        return None;
    }
    let x = input.x();
    let quartic = Expr::add([
        a.clone(),
        Expr::mul([b.clone(), integer_power(&x, 2)?]),
        Expr::mul([c.clone(), integer_power(&x, 4)?]),
    ]);
    Some(RulePlan::new(Expr::mul([
        scale,
        power_primitive(&quartic, p)?,
    ])))
}

pub(super) const QUARTIC_TRINOMIAL_PAIR_PROPORTIONAL: CompiledRule = integ_rule!(
    "rubi-1-curated-quartic-trinomial-pair-proportional",
    536,
    product_pattern,
    quartic_trinomial_pair_proportional
);

pub(super) const QUARTIC_PERFECT_SQUARE_PAIR: CompiledRule = integ_rule!(
    "rubi-1-curated-quartic-perfect-square-pair",
    535,
    product_pattern,
    quartic_perfect_square_pair
);

pub(super) const QUARTIC_FACTOR_PAIR: CompiledRule = integ_rule!(
    "rubi-1-curated-quartic-factor-pair",
    534,
    product_pattern,
    quartic_factor_pair
);

pub(super) const QUARTIC_DERIVATIVE_SUBSTITUTION: CompiledRule = integ_rule!(
    "rubi-1-curated-quartic-derivative-substitution",
    533,
    product_pattern,
    quartic_derivative_substitution
);
