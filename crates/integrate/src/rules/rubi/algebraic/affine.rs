//! Affine and polynomial-affine descriptors and their guarded reductions.

use std::cmp::Ordering;
use std::collections::HashMap;

use num_rational::BigRational;
use num_traits::*;
use symrs_core::{Expr, Symbol, pattern::Pattern, traversal::substitute};

use super::super::super::scalar::*;
use super::super::super::shape::*;
use super::support::*;
use crate::{CompiledRule, RuleInput, RulePlan, integ_rule};

fn affine_pair_sum_minus_two(input: &RuleInput<'_>) -> Option<RulePlan> {
    let scan = scan_product(input)?;
    let (a, b, m, c, d, n) = two_affines(&scan)?;
    let constant = scan.constant()?.clone();
    let sum = m.clone() + n.clone() + BigRational::from_integer(2.into());
    if !sum.is_zero() || is_minus_one(m) {
        return None;
    }
    if !bounded_exponent(m, 64, 8) || !bounded_exponent(n, 64, 8) {
        return None;
    }
    let delta = Expr::add([
        Expr::mul([b.clone(), c.clone()]),
        neg(Expr::mul([a.clone(), d.clone()])),
    ]);
    if expression_is_zero(&delta) {
        return None;
    }
    let u = Expr::add([a.clone(), Expr::mul([b.clone(), input.x()])]);
    let v = Expr::add([c.clone(), Expr::mul([d.clone(), input.x()])]);
    let next_m = m.clone() + BigRational::one();
    let next_n = n.clone() + BigRational::one();
    let value = ratio(
        Expr::mul([exact_power(&u, &next_m)?, exact_power(&v, &next_n)?]),
        Expr::mul([delta, Expr::from_normalized_rational(next_m)]),
    )?;
    Some(RulePlan::new(Expr::mul([constant, value])))
}

fn affine_pair_proportional(input: &RuleInput<'_>) -> Option<RulePlan> {
    let scan = scan_product(input)?;
    let (a, b, m, c, d, n) = two_affines(&scan)?;
    let constant = scan.constant()?.clone();
    if Expr::mul([c.clone(), b.clone()]) != Expr::mul([a.clone(), d.clone()]) {
        return None;
    }
    let lambda = ratio(d.clone(), b.clone())?;
    if !n.is_integer() && exact_sign(&lambda)? != Ordering::Greater {
        return None;
    }
    if !bounded_exponent(m, 64, 8) || !bounded_exponent(n, 64, 8) {
        return None;
    }
    let u = Expr::add([a.clone(), Expr::mul([b.clone(), input.x()])]);
    let value = ratio(
        Expr::mul([
            exact_power(&lambda, n)?,
            power_primitive(&u, &(m.clone() + n.clone()))?,
        ]),
        b.clone(),
    )?;
    Some(RulePlan::new(Expr::mul([constant, value])))
}

fn affine_pair_reciprocal_even(input: &RuleInput<'_>) -> Option<RulePlan> {
    let scan = scan_product(input)?;
    let (a, b, m, c, d, n) = two_affines(&scan)?;
    let constant = scan.constant()?.clone();
    if m != n || is_minus_one(m) {
        return None;
    }
    let exponent = integer_value(m)?;
    if exponent == 0 || exponent.abs() > 16 {
        return None;
    }
    let relation = Expr::add([
        Expr::mul([b.clone(), c.clone()]),
        Expr::mul([a.clone(), d.clone()]),
    ]);
    if relation != Expr::integer(0) {
        return None;
    }
    let x_squared = integer_power(&input.x(), 2)?;
    let quadratic = Expr::add([
        Expr::mul([a.clone(), c.clone()]),
        Expr::mul([Expr::mul([b.clone(), d.clone()]), x_squared]),
    ]);
    Some(RulePlan::new(Expr::integer(0)).with_integral(constant, exact_power(&quadratic, m)?))
}

fn affine_pair_reciprocal_radical_pattern(x: &Symbol) -> Pattern {
    mul([
        power(affine_named(x, "a", "b"), literal(-1)),
        power(affine_named(x, "c", "d"), Pattern::Literal(q(-1, 2))),
        Pattern::opt_mul_factor("k"),
    ])
}

fn affine_pair_reciprocal_radical(input: &RuleInput<'_>) -> Option<RulePlan> {
    let (a, b) = linear_parts(input)?;
    let (c, d) = linear_parts_named(input, "c", "d")?;
    let constant = input.binding("k");
    if !input.is_constant(constant) || exact_sign(d)? == Ordering::Equal {
        return None;
    }

    // u = sqrt(c + d*x) gives 2*constant du / (b*u^2 + a*d - b*c).
    let offset = Expr::add([
        Expr::mul([b.clone(), c.clone()]),
        neg(Expr::mul([a.clone(), d.clone()])),
    ]);
    let u = root(Expr::add([c.clone(), Expr::mul([d.clone(), input.x()])]));
    Some(RulePlan::new(Expr::mul([
        Expr::integer(2),
        constant.clone(),
        reciprocal_quadratic_base(b, &offset, &u)?,
    ])))
}

fn affine_pair_half_integer_substitution(input: &RuleInput<'_>) -> Option<RulePlan> {
    let scan = scan_product(input)?;
    let constant = scan.constant()?.clone();
    let (a, b, m, c, d, n) = two_affines(&scan)?;
    let x = input.x();
    half_integer_attempt(&constant, (a, b, m, c, d, n), &x)
        .or_else(|| half_integer_attempt(&constant, (c, d, n, a, b, m), &x))
}

fn half_integer_attempt(
    constant: &Expr,
    (a, b, m, c, d, n): FactorPairRefs<'_>,
    x: &Expr,
) -> Option<RulePlan> {
    if m.is_integer() || n.is_integer() {
        return None;
    }
    let two_m = half_integer_value(m)?;
    let two_n = half_integer_value(n)?;
    let exponent = integer_value(&(m.clone() + n.clone() + BigRational::from_integer(2.into())))?;
    if !(1..=8).contains(&exponent) || two_m.abs() > 20 || two_n.abs() > 20 || two_m + 1 < 0 {
        return None;
    }
    let delta = Expr::add([
        Expr::mul([a.clone(), d.clone()]),
        neg(Expr::mul([b.clone(), c.clone()])),
    ]);
    if expression_is_zero(&delta) {
        return None;
    }
    let coefficient = Expr::mul([Expr::integer(-2), integer_power(&delta, exponent - 1)?]);
    let u = Expr::symbol(AFFINE_SUBSTITUTION);
    let quadratic = Expr::add([
        Expr::mul([d.clone(), integer_power(&u, 2)?]),
        neg(b.clone()),
    ]);
    let primitive = binomial_rational_primitive(
        &coefficient,
        two_m + 1,
        exponent,
        d,
        b,
        &quadratic,
        AFFINE_SUBSTITUTION,
    )?;
    let argument = ratio(
        Expr::add([a.clone(), Expr::mul([b.clone(), x.clone()])]),
        Expr::add([c.clone(), Expr::mul([d.clone(), x.clone()])]),
    )?;
    let replacement = exact_power(&argument, &rational(1, 2))?;
    let value = substitute(&primitive, &HashMap::from([(u, replacement)])).ok()?;
    Some(RulePlan::new(Expr::mul([constant.clone(), value])))
}

fn binomial_rational_primitive(
    coefficient: &Expr,
    numerator_power: i64,
    denominator_power: i64,
    d: &Expr,
    b: &Expr,
    quadratic: &Expr,
    variable: &str,
) -> Option<Expr> {
    if denominator_power == 0 {
        let u = Expr::symbol(variable);
        return Some(Expr::mul([
            coefficient.clone(),
            ratio(
                integer_power(&u, numerator_power + 1)?,
                Expr::integer(numerator_power + 1),
            )?,
        ]));
    }
    if numerator_power >= 2 {
        let lower = Expr::mul([coefficient.clone(), ratio(b.clone(), d.clone())?]);
        let upper = ratio(coefficient.clone(), d.clone())?;
        let first = binomial_rational_primitive(
            &lower,
            numerator_power - 2,
            denominator_power,
            d,
            b,
            quadratic,
            variable,
        )?;
        let second = binomial_rational_primitive(
            &upper,
            numerator_power - 2,
            denominator_power - 1,
            d,
            b,
            quadratic,
            variable,
        )?;
        return Some(Expr::add([first, second]));
    }
    if numerator_power == 1 {
        if denominator_power == 1 {
            return ratio(
                Expr::mul([coefficient.clone(), Expr::log_abs(quadratic.clone())]),
                Expr::mul([Expr::integer(2), d.clone()]),
            );
        }
        return ratio(
            Expr::mul([
                coefficient.clone(),
                integer_power(quadratic, 1 - denominator_power)?,
            ]),
            Expr::mul([
                Expr::integer(-2),
                d.clone(),
                Expr::integer(denominator_power - 1),
            ]),
        );
    }
    reciprocal_quadratic_primitive(
        coefficient,
        d,
        b,
        &Expr::symbol(variable),
        denominator_power,
    )
}

fn reciprocal_quadratic_primitive(
    coefficient: &Expr,
    d: &Expr,
    b: &Expr,
    u: &Expr,
    power: i64,
) -> Option<Expr> {
    if power < 1 {
        return None;
    }
    if power == 1 {
        return Some(Expr::mul([
            coefficient.clone(),
            reciprocal_quadratic_base(d, b, u)?,
        ]));
    }
    let previous = reciprocal_quadratic_primitive(coefficient, d, b, u, power - 1)?;
    let quadratic = Expr::add([Expr::mul([d.clone(), integer_power(u, 2)?]), neg(b.clone())]);
    let numerator = Expr::add([
        Expr::mul([Expr::integer(3 - 2 * power), previous]),
        neg(Expr::mul([
            coefficient.clone(),
            u.clone(),
            integer_power(&quadratic, 1 - power)?,
        ])),
    ]);
    ratio(
        numerator,
        Expr::mul([Expr::integer(2), b.clone(), Expr::integer(power - 1)]),
    )
}

fn reciprocal_quadratic_base(d: &Expr, b: &Expr, u: &Expr) -> Option<Expr> {
    let sign = exact_sign(&Expr::mul([b.clone(), d.clone()]))?;
    let quotient = ratio(b.clone(), d.clone())?;
    match sign {
        Ordering::Greater => {
            let scale = root(quotient);
            let argument = ratio(
                Expr::add([u.clone(), neg(scale.clone())]),
                Expr::add([u.clone(), scale.clone()]),
            )?;
            ratio(
                Expr::log_abs(argument),
                Expr::mul([Expr::integer(2), d.clone(), scale]),
            )
        }
        Ordering::Less => {
            let scale = root(neg(quotient));
            ratio(
                Expr::arctan(ratio(u.clone(), scale.clone())?),
                Expr::mul([d.clone(), scale]),
            )
        }
        Ordering::Equal => None,
    }
}

fn affine_pair_degree_reduction(input: &RuleInput<'_>) -> Option<RulePlan> {
    let scan = scan_product(input)?;
    let (a, b, m, c, d, n) = two_affines(&scan)?;
    let degree = scan.degree();
    if degree == 0 || degree > 6 {
        return None;
    }
    if !bounded_exponent(m, 64, 8) || !bounded_exponent(n, 64, 8) {
        return None;
    }
    let shift = m.clone() + n.clone() + BigRational::from_integer(((degree + 1) as i64).into());
    if shift.is_zero() {
        return None;
    }
    let leading = coefficient_at(&scan.polynomial, degree);
    let scaled = Expr::mul([
        d.clone(),
        integer_power(b, degree as i64)?,
        Expr::from_normalized_rational(shift.clone()),
    ]);
    let u = Expr::add([a.clone(), Expr::mul([b.clone(), input.x()])]);
    let v = Expr::add([c.clone(), Expr::mul([d.clone(), input.x()])]);
    let u_power = polynomial_power(&[a.clone(), b.clone()], degree, degree)?;
    let u_previous = polynomial_power(&[a.clone(), b.clone()], degree - 1, degree)?;
    let delta = Expr::add([
        Expr::mul([b.clone(), c.clone()]),
        neg(Expr::mul([a.clone(), d.clone()])),
    ]);
    let raised = m.clone() + BigRational::from_integer((degree as i64).into());
    let mut bracket = vec![Expr::integer(0); degree + 1];
    for (index, entry) in bracket.iter_mut().enumerate().take(degree + 1) {
        let mut value = Expr::mul([scaled.clone(), coefficient_at(&scan.polynomial, index)]);
        value -= Expr::mul([
            d.clone(),
            leading.clone(),
            Expr::from_normalized_rational(shift.clone()),
            coefficient_at(&u_power, index),
        ]);
        value -= Expr::mul([
            leading.clone(),
            delta.clone(),
            Expr::from_normalized_rational(raised.clone()),
            coefficient_at(&u_previous, index),
        ]);
        *entry = value;
    }
    while bracket.len() > 1 && expression_is_zero(bracket.last()?) {
        bracket.pop();
    }
    let denominator = Expr::mul([
        d.clone(),
        integer_power(b, degree as i64)?,
        Expr::from_normalized_rational(shift),
    ]);
    let direct = ratio(
        Expr::mul([
            leading,
            exact_power(&u, &raised)?,
            exact_power(&v, &(n.clone() + BigRational::one()))?,
        ]),
        denominator.clone(),
    )?;
    let mut plan = RulePlan::new(direct);
    if !(bracket.len() == 1 && expression_is_zero(&bracket[0])) {
        let bracket = polynomial_expr(&bracket, &input.x());
        let integrand = Expr::mul([bracket, exact_power(&u, m)?, exact_power(&v, n)?]);
        plan = plan.with_integral(ratio(Expr::integer(1), denominator)?, integrand);
    }
    Some(plan)
}

fn polynomial_affine_shift(input: &RuleInput<'_>) -> Option<RulePlan> {
    let scan = scan_product(input)?;
    let (a, b, exponent) = one_affine(&scan)?;
    let degree = scan.degree();
    if degree == 0 || degree > 6 || !bounded_exponent(exponent, 64, 8) {
        return None;
    }
    let shifted = affine_taylor_coefficients(&scan.polynomial, a, b)?;
    let u = Expr::add([a.clone(), Expr::mul([b.clone(), input.x()])]);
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
            Expr::mul([coefficient.clone(), power_primitive(&u, &power)?]),
            b.clone(),
        )?);
    }
    Some(RulePlan::new(Expr::add(terms)))
}

pub(super) const AFFINE_PAIR_SUM_MINUS_TWO: CompiledRule = integ_rule!(
    "rubi-1-curated-affine-pair-sum-minus-two",
    558,
    product_pattern,
    affine_pair_sum_minus_two
);

pub(super) const AFFINE_PAIR_PROPORTIONAL: CompiledRule = integ_rule!(
    "rubi-1-curated-affine-pair-proportional",
    557,
    product_pattern,
    affine_pair_proportional
);

pub(super) const AFFINE_PAIR_RECIPROCAL_EVEN: CompiledRule = integ_rule!(
    "rubi-1-curated-affine-pair-reciprocal-even",
    556,
    product_pattern,
    affine_pair_reciprocal_even
);

pub(super) const AFFINE_PAIR_HALF_INTEGER_SUBSTITUTION: CompiledRule = integ_rule!(
    "rubi-1-curated-affine-pair-half-integer-substitution",
    555,
    product_pattern,
    affine_pair_half_integer_substitution
);

pub(super) const AFFINE_PAIR_RECIPROCAL_RADICAL: CompiledRule = integ_rule!(
    "rubi-1-curated-affine-pair-reciprocal-radical",
    586,
    affine_pair_reciprocal_radical_pattern,
    affine_pair_reciprocal_radical
);

pub(super) const AFFINE_PAIR_DEGREE_REDUCTION: CompiledRule = integ_rule!(
    "rubi-1-curated-affine-pair-degree-reduction",
    553,
    product_pattern,
    affine_pair_degree_reduction
);

pub(super) const POLYNOMIAL_AFFINE_SHIFT: CompiledRule = integ_rule!(
    "rubi-1-curated-polynomial-affine-shift",
    552,
    product_pattern,
    polynomial_affine_shift
);
