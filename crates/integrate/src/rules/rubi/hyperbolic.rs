//! Curated chapter 6 RUBI rules for polynomial-weighted hyperbolic power
//! products.
//!
//! Integer powers of a linear polynomial times same-argument integer powers
//! of sinh/cosh and of tanh/sech are reduced with the MIT RUBI recurrences.
//! The tanh, coth, sech, and csch reductions are restricted to the real
//! elementary subset; the corresponding rules for circular functions live in
//! the sibling `circular` module.

use symrs_core::{Expr, Symbol, pattern::Pattern};

use super::super::scalar::integer_exponent;

use super::super::shape::{affine, call, linear_parts, literal, mul, neg, power, q, ratio, unary};
use super::support::{
    MAX_POWER, coth_even_antiderivative, csch_even_antiderivative, factor_power, function_power,
    linear_expression, polynomial, polynomial_parts, polynomial_power, sech_even_antiderivative,
    tanh_even_antiderivative,
};
use crate::{RuleInput, RulePlan};

pub(super) const RULES: &[crate::CompiledRule] = &[
    crate::integ_rule!(
        "rubi-6-curated-polynomial-sinh-cosh-powers",
        630,
        polynomial_sinh_cosh_pattern,
        sinh_cosh_powers
    ),
    crate::integ_rule!(
        "rubi-6-curated-polynomial-sinh-power",
        630,
        polynomial_sinh_pattern,
        sinh_power
    ),
    crate::integ_rule!(
        "rubi-6-curated-polynomial-cosh-power",
        630,
        polynomial_cosh_pattern,
        cosh_power
    ),
    crate::integ_rule!(
        "rubi-6-curated-polynomial-tanh-sech-squared",
        630,
        polynomial_tanh_sech_pattern,
        tanh_sech_squared
    ),
    crate::integ_rule!(
        "rubi-6-curated-polynomial-coth-csch-squared",
        630,
        polynomial_coth_csch_pattern,
        coth_csch_squared
    ),
    crate::integ_rule!(
        "rubi-6-curated-polynomial-sech-squared",
        630,
        polynomial_sech_squared_pattern,
        sech_squared
    ),
    crate::integ_rule!(
        "rubi-6-curated-polynomial-csch-squared",
        630,
        polynomial_csch_squared_pattern,
        csch_squared
    ),
    crate::integ_rule!(
        "rubi-6-curated-linear-tanh-even-power",
        630,
        linear_tanh_pattern,
        tanh_even_power
    ),
    crate::integ_rule!(
        "rubi-6-curated-linear-coth-even-power",
        630,
        linear_coth_pattern,
        coth_even_power
    ),
    crate::integ_rule!(
        "rubi-6-curated-linear-sech-even-power",
        630,
        linear_sech_pattern,
        sech_even_power
    ),
    crate::integ_rule!(
        "rubi-6-curated-linear-csch-even-power",
        630,
        linear_csch_pattern,
        csch_even_power
    ),
    crate::integ_rule!(
        "rubi-6-curated-linear-sech-tanh-product",
        630,
        linear_sech_tanh_pattern,
        sech_tanh_product
    ),
    crate::integ_rule!(
        "rubi-6-curated-linear-csch-coth-product",
        630,
        linear_csch_coth_pattern,
        csch_coth_product
    ),
];

fn polynomial_sinh_cosh_pattern(x: &Symbol) -> Pattern {
    mul([
        polynomial_power(x),
        function_power("sinh", x, "n"),
        function_power("cosh", x, "p"),
    ])
}

fn polynomial_sinh_pattern(x: &Symbol) -> Pattern {
    mul([polynomial_power(x), function_power("sinh", x, "n")])
}

fn polynomial_cosh_pattern(x: &Symbol) -> Pattern {
    mul([polynomial_power(x), function_power("cosh", x, "n")])
}

fn polynomial_tanh_sech_pattern(x: &Symbol) -> Pattern {
    mul([
        polynomial_power(x),
        function_power("tanh", x, "n"),
        power(call("sech", affine(x)), literal(2)),
    ])
}

fn polynomial_coth_csch_pattern(x: &Symbol) -> Pattern {
    mul([
        polynomial_power(x),
        function_power("coth", x, "n"),
        power(call("csch", affine(x)), literal(2)),
    ])
}

fn polynomial_sech_squared_pattern(x: &Symbol) -> Pattern {
    mul([polynomial(x), power(call("sech", affine(x)), literal(2))])
}

fn polynomial_csch_squared_pattern(x: &Symbol) -> Pattern {
    mul([polynomial(x), power(call("csch", affine(x)), literal(2))])
}

fn linear_tanh_pattern(x: &Symbol) -> Pattern {
    mul([polynomial(x), function_power("tanh", x, "n")])
}

fn linear_coth_pattern(x: &Symbol) -> Pattern {
    mul([polynomial(x), function_power("coth", x, "n")])
}

fn linear_sech_pattern(x: &Symbol) -> Pattern {
    mul([polynomial(x), function_power("sech", x, "n")])
}

fn linear_csch_pattern(x: &Symbol) -> Pattern {
    mul([polynomial(x), function_power("csch", x, "n")])
}

fn linear_sech_tanh_pattern(x: &Symbol) -> Pattern {
    mul([
        polynomial(x),
        function_power("sech", x, "n"),
        call("tanh", affine(x)),
    ])
}

fn linear_csch_coth_pattern(x: &Symbol) -> Pattern {
    mul([
        polynomial(x),
        function_power("csch", x, "n"),
        call("coth", affine(x)),
    ])
}

fn sinh_cosh_powers(input: &RuleInput<'_>) -> Option<RulePlan> {
    let m = integer_exponent(input, "m")?;
    let n = integer_exponent(input, "n")?;
    let p = integer_exponent(input, "p")?;
    if !(1..=MAX_POWER).contains(&m)
        || !(1..=MAX_POWER).contains(&n)
        || !(1..=MAX_POWER).contains(&p)
    {
        return None;
    }
    let (a, b) = linear_parts(input)?;
    let (c, d) = polynomial_parts(input)?;
    let x = input.x();
    let u = linear_expression(a, b, &x);
    let polynomial = linear_expression(&c, &d, &x);
    let hyperbolic_sine = unary("sinh", u.clone());
    let hyperbolic_cosine = unary("cosh", u);
    if p == 1 {
        let denominator = Expr::mul([b.clone(), Expr::integer(n + 1)]);
        let primitive = ratio(
            Expr::mul([
                factor_power(&polynomial, m),
                factor_power(&hyperbolic_sine, n + 1),
            ]),
            denominator.clone(),
        )?;
        let weight = ratio(Expr::mul([neg(d.clone()), Expr::integer(m)]), denominator)?;
        let child = Expr::mul([
            factor_power(&polynomial, m - 1),
            factor_power(&hyperbolic_sine, n + 1),
        ]);
        return Some(RulePlan::new(primitive).with_integral(weight, child));
    }
    let total = n + p;
    let denominator = Expr::mul([b.clone(), Expr::integer(total)]);
    let primitive = ratio(
        Expr::mul([
            factor_power(&polynomial, m),
            factor_power(&hyperbolic_sine, n + 1),
            factor_power(&hyperbolic_cosine, p - 1),
        ]),
        denominator.clone(),
    )?;
    let first_weight = ratio(Expr::mul([neg(d.clone()), Expr::integer(m)]), denominator)?;
    let first_child = Expr::mul([
        factor_power(&polynomial, m - 1),
        factor_power(&hyperbolic_sine, n + 1),
        factor_power(&hyperbolic_cosine, p - 1),
    ]);
    let second_child = Expr::mul([
        factor_power(&polynomial, m),
        factor_power(&hyperbolic_sine, n),
        factor_power(&hyperbolic_cosine, p - 2),
    ]);
    Some(
        RulePlan::new(primitive)
            .with_integral(first_weight, first_child)
            .with_integral(q(p - 1, total), second_child),
    )
}

fn sinh_power(input: &RuleInput<'_>) -> Option<RulePlan> {
    let m = integer_exponent(input, "m")?;
    let n = integer_exponent(input, "n")?;
    if !(1..=MAX_POWER).contains(&m) || !(1..=MAX_POWER).contains(&n) {
        return None;
    }
    let (a, b) = linear_parts(input)?;
    let (c, d) = polynomial_parts(input)?;
    let x = input.x();
    let u = linear_expression(a, b, &x);
    let polynomial = linear_expression(&c, &d, &x);
    let hyperbolic_sine = unary("sinh", u.clone());
    let hyperbolic_cosine = unary("cosh", u);
    if n == 1 {
        let primitive = ratio(
            Expr::mul([factor_power(&polynomial, m), hyperbolic_cosine.clone()]),
            b.clone(),
        )?;
        let weight = ratio(Expr::mul([neg(d.clone()), Expr::integer(m)]), b.clone())?;
        let child = Expr::mul([factor_power(&polynomial, m - 1), hyperbolic_cosine]);
        return Some(RulePlan::new(primitive).with_integral(weight, child));
    }
    let denominator = Expr::mul([b.clone(), Expr::integer(n)]);
    let primitive = ratio(
        Expr::mul([
            factor_power(&polynomial, m),
            factor_power(&hyperbolic_sine, n - 1),
            hyperbolic_cosine.clone(),
        ]),
        denominator.clone(),
    )?;
    let first_weight = ratio(Expr::mul([neg(d.clone()), Expr::integer(m)]), denominator)?;
    let first_child = Expr::mul([
        factor_power(&polynomial, m - 1),
        factor_power(&hyperbolic_sine, n - 1),
        hyperbolic_cosine,
    ]);
    let second_child = Expr::mul([
        factor_power(&polynomial, m),
        factor_power(&hyperbolic_sine, n - 2),
    ]);
    Some(
        RulePlan::new(primitive)
            .with_integral(first_weight, first_child)
            .with_integral(q(1 - n, n), second_child),
    )
}

fn cosh_power(input: &RuleInput<'_>) -> Option<RulePlan> {
    let m = integer_exponent(input, "m")?;
    let n = integer_exponent(input, "n")?;
    if !(1..=MAX_POWER).contains(&m) || !(1..=MAX_POWER).contains(&n) {
        return None;
    }
    let (a, b) = linear_parts(input)?;
    let (c, d) = polynomial_parts(input)?;
    let x = input.x();
    let u = linear_expression(a, b, &x);
    let polynomial = linear_expression(&c, &d, &x);
    let hyperbolic_sine = unary("sinh", u.clone());
    let hyperbolic_cosine = unary("cosh", u);
    if n == 1 {
        let primitive = ratio(
            Expr::mul([factor_power(&polynomial, m), hyperbolic_sine.clone()]),
            b.clone(),
        )?;
        let weight = ratio(Expr::mul([neg(d.clone()), Expr::integer(m)]), b.clone())?;
        let child = Expr::mul([factor_power(&polynomial, m - 1), hyperbolic_sine]);
        return Some(RulePlan::new(primitive).with_integral(weight, child));
    }
    let denominator = Expr::mul([b.clone(), Expr::integer(n)]);
    let primitive = ratio(
        Expr::mul([
            factor_power(&polynomial, m),
            factor_power(&hyperbolic_cosine, n - 1),
            hyperbolic_sine.clone(),
        ]),
        denominator.clone(),
    )?;
    let first_weight = ratio(Expr::mul([neg(d.clone()), Expr::integer(m)]), denominator)?;
    let first_child = Expr::mul([
        factor_power(&polynomial, m - 1),
        factor_power(&hyperbolic_cosine, n - 1),
        hyperbolic_sine,
    ]);
    let second_child = Expr::mul([
        factor_power(&polynomial, m),
        factor_power(&hyperbolic_cosine, n - 2),
    ]);
    Some(
        RulePlan::new(primitive)
            .with_integral(first_weight, first_child)
            .with_integral(q(n - 1, n), second_child),
    )
}

fn tanh_sech_squared(input: &RuleInput<'_>) -> Option<RulePlan> {
    let m = integer_exponent(input, "m")?;
    let n = integer_exponent(input, "n")?;
    if !(1..=MAX_POWER).contains(&m) || !(0..=MAX_POWER).contains(&n) {
        return None;
    }
    if m != 1 && !(m == 2 && n % 2 == 1) {
        return None;
    }
    let (a, b) = linear_parts(input)?;
    let (c, d) = polynomial_parts(input)?;
    let x = input.x();
    let u = linear_expression(a, b, &x);
    let polynomial = linear_expression(&c, &d, &x);
    let tangent = unary("tanh", u);
    let denominator = Expr::mul([b.clone(), Expr::integer(n + 1)]);
    let primitive = ratio(
        Expr::mul([factor_power(&polynomial, m), factor_power(&tangent, n + 1)]),
        denominator.clone(),
    )?;
    let weight = ratio(Expr::mul([neg(d.clone()), Expr::integer(m)]), denominator)?;
    let child = Expr::mul([
        factor_power(&polynomial, m - 1),
        factor_power(&tangent, n + 1),
    ]);
    Some(RulePlan::new(primitive).with_integral(weight, child))
}

fn coth_csch_squared(input: &RuleInput<'_>) -> Option<RulePlan> {
    let m = integer_exponent(input, "m")?;
    let n = integer_exponent(input, "n")?;
    if !(1..=MAX_POWER).contains(&m) || !(0..=MAX_POWER).contains(&n) {
        return None;
    }
    if m != 1 && !(m == 2 && n % 2 == 1) {
        return None;
    }
    let (a, b) = linear_parts(input)?;
    let (c, d) = polynomial_parts(input)?;
    let x = input.x();
    let u = linear_expression(a, b, &x);
    let polynomial = linear_expression(&c, &d, &x);
    let cotangent = unary("coth", u);
    let denominator = Expr::mul([b.clone(), Expr::integer(n + 1)]);
    let primitive = ratio(
        Expr::mul([
            Expr::integer(-1),
            factor_power(&polynomial, m),
            factor_power(&cotangent, n + 1),
        ]),
        denominator.clone(),
    )?;
    let weight = ratio(Expr::mul([d.clone(), Expr::integer(m)]), denominator)?;
    let child = Expr::mul([
        factor_power(&polynomial, m - 1),
        factor_power(&cotangent, n + 1),
    ]);
    Some(RulePlan::new(primitive).with_integral(weight, child))
}

fn sech_squared(input: &RuleInput<'_>) -> Option<RulePlan> {
    let (a, b) = linear_parts(input)?;
    let (c, d) = polynomial_parts(input)?;
    let x = input.x();
    let u = linear_expression(a, b, &x);
    let polynomial = linear_expression(&c, &d, &x);
    let tangent = unary("tanh", u);
    let primitive = ratio(Expr::mul([polynomial, tangent.clone()]), b.clone())?;
    Some(RulePlan::new(primitive).with_integral(ratio(neg(d.clone()), b.clone())?, tangent))
}

fn csch_squared(input: &RuleInput<'_>) -> Option<RulePlan> {
    let (a, b) = linear_parts(input)?;
    let (c, d) = polynomial_parts(input)?;
    let x = input.x();
    let u = linear_expression(a, b, &x);
    let polynomial = linear_expression(&c, &d, &x);
    let cotangent = unary("coth", u);
    let primitive = ratio(
        Expr::mul([Expr::integer(-1), polynomial, cotangent.clone()]),
        b.clone(),
    )?;
    Some(RulePlan::new(primitive).with_integral(ratio(d.clone(), b.clone())?, cotangent))
}

fn tanh_even_power(input: &RuleInput<'_>) -> Option<RulePlan> {
    let n = integer_exponent(input, "n")?;
    if !(2..=MAX_POWER).contains(&n) || n % 2 != 0 {
        return None;
    }
    let (a, b) = linear_parts(input)?;
    let (c, d) = polynomial_parts(input)?;
    let x = input.x();
    let u = linear_expression(a, b, &x);
    let polynomial = linear_expression(&c, &d, &x);
    let anti = tanh_even_antiderivative(&u, n / 2);
    let primitive = ratio(Expr::mul([polynomial, anti.clone()]), b.clone())?;
    Some(RulePlan::new(primitive).with_integral(ratio(neg(d.clone()), b.clone())?, anti))
}

fn coth_even_power(input: &RuleInput<'_>) -> Option<RulePlan> {
    let n = integer_exponent(input, "n")?;
    if !(2..=MAX_POWER).contains(&n) || n % 2 != 0 {
        return None;
    }
    let (a, b) = linear_parts(input)?;
    let (c, d) = polynomial_parts(input)?;
    let x = input.x();
    let u = linear_expression(a, b, &x);
    let polynomial = linear_expression(&c, &d, &x);
    let anti = coth_even_antiderivative(&u, n / 2);
    let primitive = ratio(Expr::mul([polynomial, anti.clone()]), b.clone())?;
    Some(RulePlan::new(primitive).with_integral(ratio(neg(d.clone()), b.clone())?, anti))
}

fn sech_even_power(input: &RuleInput<'_>) -> Option<RulePlan> {
    let n = integer_exponent(input, "n")?;
    if !(2..=MAX_POWER).contains(&n) || n % 2 != 0 {
        return None;
    }
    let (a, b) = linear_parts(input)?;
    let (c, d) = polynomial_parts(input)?;
    let x = input.x();
    let u = linear_expression(a, b, &x);
    let polynomial = linear_expression(&c, &d, &x);
    let anti = sech_even_antiderivative(&u, n / 2);
    let primitive = ratio(Expr::mul([polynomial, anti.clone()]), b.clone())?;
    Some(RulePlan::new(primitive).with_integral(ratio(neg(d.clone()), b.clone())?, anti))
}

fn csch_even_power(input: &RuleInput<'_>) -> Option<RulePlan> {
    let n = integer_exponent(input, "n")?;
    if !(2..=MAX_POWER).contains(&n) || n % 2 != 0 {
        return None;
    }
    let (a, b) = linear_parts(input)?;
    let (c, d) = polynomial_parts(input)?;
    let x = input.x();
    let u = linear_expression(a, b, &x);
    let polynomial = linear_expression(&c, &d, &x);
    let anti = csch_even_antiderivative(&u, n / 2);
    let primitive = ratio(Expr::mul([polynomial, anti.clone()]), b.clone())?;
    Some(RulePlan::new(primitive).with_integral(ratio(neg(d.clone()), b.clone())?, anti))
}

fn sech_tanh_product(input: &RuleInput<'_>) -> Option<RulePlan> {
    let n = integer_exponent(input, "n")?;
    if !(1..=MAX_POWER).contains(&n) {
        return None;
    }
    let (a, b) = linear_parts(input)?;
    let (c, d) = polynomial_parts(input)?;
    let x = input.x();
    let u = linear_expression(a, b, &x);
    let polynomial = linear_expression(&c, &d, &x);
    let secant = unary("sech", u);
    let denominator = Expr::mul([b.clone(), Expr::integer(n)]);
    let primitive = ratio(
        Expr::mul([Expr::integer(-1), polynomial, factor_power(&secant, n)]),
        denominator.clone(),
    )?;
    Some(
        RulePlan::new(primitive)
            .with_integral(ratio(d.clone(), denominator)?, factor_power(&secant, n)),
    )
}

fn csch_coth_product(input: &RuleInput<'_>) -> Option<RulePlan> {
    let n = integer_exponent(input, "n")?;
    if !(1..=MAX_POWER).contains(&n) {
        return None;
    }
    let (a, b) = linear_parts(input)?;
    let (c, d) = polynomial_parts(input)?;
    let x = input.x();
    let u = linear_expression(a, b, &x);
    let polynomial = linear_expression(&c, &d, &x);
    let cosecant = unary("csch", u);
    let denominator = Expr::mul([b.clone(), Expr::integer(n)]);
    let primitive = ratio(
        Expr::mul([Expr::integer(-1), polynomial, factor_power(&cosecant, n)]),
        denominator.clone(),
    )?;
    Some(
        RulePlan::new(primitive)
            .with_integral(ratio(d.clone(), denominator)?, factor_power(&cosecant, n)),
    )
}
