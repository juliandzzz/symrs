//! Quadratic binomial and pairing descriptors and their guarded reductions.

use std::cmp::Ordering;
use std::collections::HashMap;

use num_rational::BigRational;
use num_traits::*;
use symrs_core::{Expr, traversal::substitute};

use super::super::super::scalar::*;
use super::super::super::shape::*;
use super::support::*;
use crate::{CompiledRule, RuleInput, RulePlan, integ_rule};

fn one_quadratic_binomial(scan: &Scan) -> Option<(&Expr, &Expr, &BigRational)> {
    match scan.bases.as_slice() {
        [(Base::QuadraticBinomial { constant, square }, p)] => Some((constant, square, p)),
        _ => None,
    }
}

fn odd_polynomial_quadratic_binomial(input: &RuleInput<'_>) -> Option<RulePlan> {
    let scan = scan_product(input)?;
    let (a, b, exponent) = one_quadratic_binomial(&scan)?;
    let degree = scan.degree();
    if degree == 0 || degree % 2 == 0 || degree > 7 || !bounded_exponent(exponent, 64, 8) {
        return None;
    }
    if scan
        .polynomial
        .iter()
        .step_by(2)
        .any(|value| !expression_is_zero(value))
    {
        return None;
    }
    let odd: Vec<Expr> = scan.polynomial.iter().skip(1).step_by(2).cloned().collect();
    let shifted = affine_taylor_coefficients(&odd, a, b)?;
    let t = Expr::symbol(ODD_SUBSTITUTION);
    let affine = Expr::add([a.clone(), Expr::mul([b.clone(), t.clone()])]);
    let mut terms = Vec::new();
    for (index, coefficient) in shifted.iter().enumerate() {
        if expression_is_zero(coefficient) {
            continue;
        }
        let power = exponent.clone() + BigRational::from_integer((index as i64).into());
        if !bounded_exponent(&power, 64, 8) {
            return None;
        }
        terms.push(ratio(
            Expr::mul([coefficient.clone(), power_primitive(&affine, &power)?]),
            b.clone(),
        )?);
    }
    let replacement = integer_power(&input.x(), 2)?;
    let primitive = substitute(&Expr::add(terms), &HashMap::from([(t, replacement)])).ok()?;
    Some(RulePlan::new(Expr::mul([
        Expr::rational(1, 2).ok()?,
        primitive,
    ])))
}

fn quadratic_binomial_pair_proportional(input: &RuleInput<'_>) -> Option<RulePlan> {
    let scan = scan_product(input)?;
    let (a, b, p, c, d, q) = two_quadratic_binomials(&scan)?;
    let constant = scan.constant()?.clone();
    if Expr::mul([c.clone(), b.clone()]) != Expr::mul([a.clone(), d.clone()]) {
        return None;
    }
    let lambda = ratio(d.clone(), b.clone())?;
    if !q.is_integer() && exact_sign(&lambda)? != Ordering::Greater {
        return None;
    }
    let weight = Expr::mul([constant, exact_power(&lambda, q)?]);
    let base = Expr::add([
        a.clone(),
        Expr::mul([b.clone(), integer_power(&input.x(), 2)?]),
    ]);
    Some(
        RulePlan::new(Expr::integer(0))
            .with_integral(weight, exact_power(&base, &(p.clone() + q.clone()))?),
    )
}

fn quadratic_binomial_pair_reciprocal_even(input: &RuleInput<'_>) -> Option<RulePlan> {
    let scan = scan_product(input)?;
    let (a, b, p, c, d, q) = two_quadratic_binomials(&scan)?;
    let constant = scan.constant()?.clone();
    if p != q {
        return None;
    }
    let exponent = integer_value(p)?;
    if exponent == 0 || exponent.abs() > 8 {
        return None;
    }
    if Expr::add([
        Expr::mul([b.clone(), c.clone()]),
        Expr::mul([a.clone(), d.clone()]),
    ]) != Expr::integer(0)
    {
        return None;
    }
    if is_minus_one(p) {
        let delta = Expr::add([
            Expr::mul([b.clone(), c.clone()]),
            neg(Expr::mul([a.clone(), d.clone()])),
        ]);
        if expression_is_zero(&delta) {
            return None;
        }
        let x = input.x();
        let first = Expr::add([a.clone(), Expr::mul([b.clone(), integer_power(&x, 2)?])]);
        let second = Expr::add([c.clone(), Expr::mul([d.clone(), integer_power(&x, 2)?])]);
        let first_weight = ratio(Expr::mul([constant.clone(), b.clone()]), delta.clone())?;
        let second_weight = neg(ratio(Expr::mul([constant, d.clone()]), delta)?);
        return Some(
            RulePlan::new(Expr::integer(0))
                .with_integral(first_weight, Expr::pow(first, -1).ok()?)
                .with_integral(second_weight, Expr::pow(second, -1).ok()?),
        );
    }
    let x = input.x();
    let quartic = Expr::add([
        Expr::mul([a.clone(), c.clone()]),
        Expr::mul([Expr::mul([b.clone(), d.clone()]), integer_power(&x, 4)?]),
    ]);
    Some(RulePlan::new(Expr::integer(0)).with_integral(constant, exact_power(&quartic, p)?))
}

fn quadratic_binomial_pair_degree_reduction(input: &RuleInput<'_>) -> Option<RulePlan> {
    let scan = scan_product(input)?;
    let (a, b, p, c, d, q) = two_quadratic_binomials(&scan)?;
    let x = input.x();
    let attempt = |expanded_exponent: &BigRational,
                   remaining: &BigRational,
                   base_constant: &Expr,
                   base_square: &Expr,
                   expanded_constant: &Expr,
                   expanded_square: &Expr|
     -> Option<RulePlan> {
        let exponent = integer_value(expanded_exponent)?;
        if !(1..=3).contains(&exponent)
            || remaining.is_integer()
            || !bounded_exponent(remaining, 64, 8)
        {
            return None;
        }
        let expanded = polynomial_power(
            &[
                expanded_constant.clone(),
                Expr::integer(0),
                expanded_square.clone(),
            ],
            usize::try_from(exponent).ok()?,
            6,
        )?;
        let numerator = multiply_polynomials(&scan.polynomial, &expanded, 4)?;
        let base = Expr::add([
            base_constant.clone(),
            Expr::mul([base_square.clone(), integer_power(&x, 2)?]),
        ]);
        Some(RulePlan::integral(Expr::mul([
            polynomial_expr(&numerator, &x),
            exact_power(&base, remaining)?,
        ])))
    };
    attempt(q, p, a, b, c, d).or_else(|| attempt(p, q, c, d, a, b))
}

fn quadratic_pair_negative_sum_reduction(input: &RuleInput<'_>) -> Option<RulePlan> {
    let scan = scan_product(input)?;
    let (a, b, p, c, d, q) = two_quadratic_binomials(&scan)?;
    let constant = scan.constant()?.clone();
    let x = input.x();
    let attempt = |u_constant: &Expr,
                   u_square: &Expr,
                   u_exponent: &BigRational,
                   v_constant: &Expr,
                   v_square: &Expr,
                   v_exponent: &BigRational|
     -> Option<RulePlan> {
        if u_exponent.clone() + v_exponent.clone() != rational(-3, 2)
            || is_minus_one(u_exponent)
            || !bounded_exponent(u_exponent, 64, 8)
        {
            return None;
        }
        let count = integer_value(v_exponent)?;
        if !(1..=4).contains(&count)
            || expression_is_zero(u_constant)
            || expression_is_zero(v_constant)
        {
            return None;
        }
        let next = u_exponent.clone() + BigRational::one();
        let u = Expr::add([
            u_constant.clone(),
            Expr::mul([u_square.clone(), integer_power(&x, 2)?]),
        ]);
        let v = Expr::add([
            v_constant.clone(),
            Expr::mul([v_square.clone(), integer_power(&x, 2)?]),
        ]);
        let direct = ratio(
            neg(Expr::mul([
                x.clone(),
                exact_power(&u, &next)?,
                exact_power(&v, v_exponent)?,
            ])),
            Expr::mul([
                Expr::integer(2),
                u_constant.clone(),
                Expr::from_normalized_rational(next.clone()),
            ]),
        )?;
        let weight = ratio(
            neg(Expr::mul([
                constant.clone(),
                v_constant.clone(),
                Expr::integer(count),
            ])),
            Expr::mul([
                u_constant.clone(),
                Expr::from_normalized_rational(next.clone()),
            ]),
        )?;
        let integrand = Expr::mul([
            exact_power(&u, &next)?,
            exact_power(&v, &(v_exponent.clone() - BigRational::one()))?,
        ]);
        Some(RulePlan::new(Expr::mul([constant.clone(), direct])).with_integral(weight, integrand))
    };
    attempt(a, b, p, c, d, q).or_else(|| attempt(c, d, q, a, b, p))
}

fn quadratic_pair_negative_sum_closed(input: &RuleInput<'_>) -> Option<RulePlan> {
    let scan = scan_product(input)?;
    let (a, b, p, c, d, q) = two_quadratic_binomials(&scan)?;
    let constant = scan.constant()?.clone();
    if p.clone() + q.clone() != rational(-5, 2) {
        return None;
    }
    if expression_is_zero(a) || expression_is_zero(c) {
        return None;
    }
    let relation = Expr::add([
        Expr::mul([
            a.clone(),
            d.clone(),
            Expr::from_normalized_rational(p.clone() + BigRational::one()),
        ]),
        Expr::mul([
            b.clone(),
            c.clone(),
            Expr::from_normalized_rational(q.clone() + BigRational::one()),
        ]),
    ]);
    if relation != Expr::integer(0) {
        return None;
    }
    let x = input.x();
    let u = Expr::add([a.clone(), Expr::mul([b.clone(), integer_power(&x, 2)?])]);
    let v = Expr::add([c.clone(), Expr::mul([d.clone(), integer_power(&x, 2)?])]);
    let value = ratio(
        Expr::mul([
            x,
            exact_power(&u, &(p.clone() + BigRational::one()))?,
            exact_power(&v, &(q.clone() + BigRational::one()))?,
        ]),
        Expr::mul([a.clone(), c.clone()]),
    )?;
    Some(RulePlan::new(Expr::mul([constant, value])))
}

pub(super) const ODD_POLYNOMIAL_QUADRATIC_BINOMIAL: CompiledRule = integ_rule!(
    "rubi-1-curated-odd-polynomial-quadratic-binomial",
    551,
    product_pattern,
    odd_polynomial_quadratic_binomial
);

pub(super) const QUADRATIC_BINOMIAL_PAIR_PROPORTIONAL: CompiledRule = integ_rule!(
    "rubi-1-curated-quadratic-binomial-pair-proportional",
    546,
    product_pattern,
    quadratic_binomial_pair_proportional
);

pub(super) const QUADRATIC_BINOMIAL_PAIR_RECIPROCAL_EVEN: CompiledRule = integ_rule!(
    "rubi-1-curated-quadratic-binomial-pair-reciprocal-even",
    545,
    product_pattern,
    quadratic_binomial_pair_reciprocal_even
);

pub(super) const QUADRATIC_PAIR_NEGATIVE_SUM_REDUCTION: CompiledRule = integ_rule!(
    "rubi-1-curated-quadratic-pair-negative-sum-reduction",
    544,
    product_pattern,
    quadratic_pair_negative_sum_reduction
);

pub(super) const QUADRATIC_PAIR_NEGATIVE_SUM_CLOSED: CompiledRule = integ_rule!(
    "rubi-1-curated-quadratic-pair-negative-sum-closed",
    543,
    product_pattern,
    quadratic_pair_negative_sum_closed
);

pub(super) const QUADRATIC_BINOMIAL_PAIR_DEGREE_REDUCTION: CompiledRule = integ_rule!(
    "rubi-1-curated-quadratic-binomial-pair-degree-reduction",
    542,
    product_pattern,
    quadratic_binomial_pair_degree_reduction
);
