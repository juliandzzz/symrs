//! Quadratic trinomial descriptors and their guarded reductions.

use std::cmp::Ordering;

use num_rational::BigRational;
use symrs_core::Expr;

use super::super::super::scalar::*;
use super::super::super::shape::*;
use super::support::*;
use crate::{CompiledRule, RuleInput, RulePlan, integ_rule};

fn quadratic_trinomial_pair_proportional(input: &RuleInput<'_>) -> Option<RulePlan> {
    let scan = scan_product(input)?;
    let (a, b, c, p, d, e, f, q) = two_quadratic_trinomials(&scan)?;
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
    let x = input.x();
    let base = Expr::add([
        a.clone(),
        Expr::mul([b.clone(), x.clone()]),
        Expr::mul([c.clone(), integer_power(&x, 2)?]),
    ]);
    Some(
        RulePlan::new(Expr::integer(0))
            .with_integral(weight, exact_power(&base, &(p.clone() + q.clone()))?),
    )
}

fn quadratic_trinomial_perfect_square_pair(input: &RuleInput<'_>) -> Option<RulePlan> {
    let scan = scan_product(input)?;
    let (a, b, c, p, d, e, f, q) = two_quadratic_trinomials(&scan)?;
    let constant = scan.constant()?.clone();
    let p_power = integer_value(p)?;
    let q_power = integer_value(q)?;
    if p_power == 0
        || q_power == 0
        || p_power.abs() > 8
        || q_power.abs() > 8
        || expression_is_zero(c)
        || expression_is_zero(f)
    {
        return None;
    }
    let first_discriminant = Expr::add([
        integer_power(b, 2)?,
        neg(Expr::mul([Expr::integer(4), a.clone(), c.clone()])),
    ]);
    let second_discriminant = Expr::add([
        integer_power(e, 2)?,
        neg(Expr::mul([Expr::integer(4), d.clone(), f.clone()])),
    ]);
    if first_discriminant != Expr::integer(0) || second_discriminant != Expr::integer(0) {
        return None;
    }
    let first_root = ratio(b.clone(), Expr::mul([Expr::integer(2), c.clone()]))?;
    let second_root = ratio(e.clone(), Expr::mul([Expr::integer(2), f.clone()]))?;
    let x = input.x();
    let first = Expr::add([x.clone(), first_root]);
    let second = Expr::add([x, second_root]);
    let weight = Expr::mul([
        constant,
        integer_power(c, p_power)?,
        integer_power(f, q_power)?,
    ]);
    let integrand = Expr::mul([
        integer_power(&first, 2 * p_power)?,
        integer_power(&second, 2 * q_power)?,
    ]);
    Some(RulePlan::new(Expr::integer(0)).with_integral(weight, integrand))
}

fn quadratic_trinomial_pair_degree_reduction(input: &RuleInput<'_>) -> Option<RulePlan> {
    let scan = scan_product(input)?;
    let (a, b, c, p, d, e, f, q) = two_quadratic_trinomials(&scan)?;
    let x = input.x();
    let attempt = |expanded_exponent: &BigRational,
                   remaining: &BigRational,
                   base_constant: &Expr,
                   base_linear: &Expr,
                   base_square: &Expr,
                   expanded_constant: &Expr,
                   expanded_linear: &Expr,
                   expanded_square: &Expr|
     -> Option<RulePlan> {
        let exponent = integer_value(expanded_exponent)?;
        if !(2..=3).contains(&exponent)
            || remaining.is_integer()
            || !bounded_exponent(remaining, 64, 8)
        {
            return None;
        }
        let expanded = polynomial_power(
            &[
                expanded_constant.clone(),
                expanded_linear.clone(),
                expanded_square.clone(),
            ],
            usize::try_from(exponent).ok()?,
            6,
        )?;
        let numerator = multiply_polynomials(&scan.polynomial, &expanded, 4)?;
        let base = Expr::add([
            base_constant.clone(),
            Expr::mul([base_linear.clone(), x.clone()]),
            Expr::mul([base_square.clone(), integer_power(&x, 2)?]),
        ]);
        Some(RulePlan::integral(Expr::mul([
            polynomial_expr(&numerator, &x),
            exact_power(&base, remaining)?,
        ])))
    };
    attempt(q, p, a, b, c, d, e, f).or_else(|| attempt(p, q, d, e, f, a, b, c))
}

pub(super) const QUADRATIC_TRINOMIAL_PAIR_PROPORTIONAL: CompiledRule = integ_rule!(
    "rubi-1-curated-quadratic-trinomial-pair-proportional",
    541,
    product_pattern,
    quadratic_trinomial_pair_proportional
);

pub(super) const QUADRATIC_TRINOMIAL_PERFECT_SQUARE_PAIR: CompiledRule = integ_rule!(
    "rubi-1-curated-quadratic-trinomial-perfect-square-pair",
    540,
    product_pattern,
    quadratic_trinomial_perfect_square_pair
);

pub(super) const QUADRATIC_TRINOMIAL_PAIR_DEGREE_REDUCTION: CompiledRule = integ_rule!(
    "rubi-1-curated-quadratic-trinomial-pair-degree-reduction",
    539,
    product_pattern,
    quadratic_trinomial_pair_degree_reduction
);
