//! Curated chapter 4 RUBI rules for polynomial-weighted circular power
//! products.
//!
//! Integer powers of a linear polynomial times same-argument integer powers
//! of sine/cosine and of tangent/secant are reduced with the MIT RUBI
//! recurrences. Tangent, cotangent, secant, and cosecant reductions are
//! restricted to the real elementary subset; the corresponding rules for
//! hyperbolic functions live in the sibling `hyperbolic` module.

use symrs_core::{Expr, Symbol, pattern::Pattern};

use super::super::scalar::integer_exponent;

use super::super::shape::{affine, call, linear_parts, literal, mul, neg, power, q, ratio, unary};
use super::support::{
    MAX_POWER, cosecant_even_antiderivative, cotangent_even_antiderivative, factor_power,
    function_power, linear_expression, polynomial, polynomial_parts, polynomial_power,
    secant_even_antiderivative, tangent_even_antiderivative,
};
use crate::{RuleInput, RulePlan};

pub(super) const RULES: &[crate::CompiledRule] = &[
    crate::integ_rule!(
        "rubi-4-curated-polynomial-sine-cosine-powers",
        630,
        polynomial_sine_cosine_pattern,
        sine_cosine_powers
    ),
    crate::integ_rule!(
        "rubi-4-curated-polynomial-sine-power",
        630,
        polynomial_sine_pattern,
        sine_power
    ),
    crate::integ_rule!(
        "rubi-4-curated-polynomial-cosine-power",
        630,
        polynomial_cosine_pattern,
        cosine_power
    ),
    crate::integ_rule!(
        "rubi-4-curated-polynomial-tangent-secant-squared",
        630,
        polynomial_tangent_secant_pattern,
        tangent_secant_squared
    ),
    crate::integ_rule!(
        "rubi-4-curated-polynomial-cotangent-cosecant-squared",
        630,
        polynomial_cotangent_cosecant_pattern,
        cotangent_cosecant_squared
    ),
    crate::integ_rule!(
        "rubi-4-curated-polynomial-secant-squared",
        630,
        polynomial_secant_squared_pattern,
        secant_squared
    ),
    crate::integ_rule!(
        "rubi-4-curated-polynomial-cosecant-squared",
        630,
        polynomial_cosecant_squared_pattern,
        cosecant_squared
    ),
    crate::integ_rule!(
        "rubi-4-curated-linear-tangent-even-power",
        630,
        linear_tangent_pattern,
        tangent_even_power
    ),
    crate::integ_rule!(
        "rubi-4-curated-linear-cotangent-even-power",
        630,
        linear_cotangent_pattern,
        cotangent_even_power
    ),
    crate::integ_rule!(
        "rubi-4-curated-linear-secant-even-power",
        630,
        linear_secant_pattern,
        secant_even_power
    ),
    crate::integ_rule!(
        "rubi-4-curated-linear-cosecant-even-power",
        630,
        linear_cosecant_pattern,
        cosecant_even_power
    ),
    crate::integ_rule!(
        "rubi-4-curated-linear-secant-tangent-product",
        630,
        linear_secant_tangent_pattern,
        secant_tangent_product
    ),
    crate::integ_rule!(
        "rubi-4-curated-linear-cosecant-cotangent-product",
        630,
        linear_cosecant_cotangent_pattern,
        cosecant_cotangent_product
    ),
];

fn polynomial_sine_cosine_pattern(x: &Symbol) -> Pattern {
    mul([
        polynomial_power(x),
        function_power("sin", x, "n"),
        function_power("cos", x, "p"),
    ])
}

fn polynomial_sine_pattern(x: &Symbol) -> Pattern {
    mul([polynomial_power(x), function_power("sin", x, "n")])
}

fn polynomial_cosine_pattern(x: &Symbol) -> Pattern {
    mul([polynomial_power(x), function_power("cos", x, "n")])
}

fn polynomial_tangent_secant_pattern(x: &Symbol) -> Pattern {
    mul([
        polynomial_power(x),
        function_power("tan", x, "n"),
        power(call("sec", affine(x)), literal(2)),
    ])
}

fn polynomial_cotangent_cosecant_pattern(x: &Symbol) -> Pattern {
    mul([
        polynomial_power(x),
        function_power("cot", x, "n"),
        power(call("csc", affine(x)), literal(2)),
    ])
}

fn polynomial_secant_squared_pattern(x: &Symbol) -> Pattern {
    mul([polynomial(x), power(call("sec", affine(x)), literal(2))])
}

fn polynomial_cosecant_squared_pattern(x: &Symbol) -> Pattern {
    mul([polynomial(x), power(call("csc", affine(x)), literal(2))])
}

fn linear_tangent_pattern(x: &Symbol) -> Pattern {
    mul([polynomial(x), function_power("tan", x, "n")])
}

fn linear_cotangent_pattern(x: &Symbol) -> Pattern {
    mul([polynomial(x), function_power("cot", x, "n")])
}

fn linear_secant_pattern(x: &Symbol) -> Pattern {
    mul([polynomial(x), function_power("sec", x, "n")])
}

fn linear_cosecant_pattern(x: &Symbol) -> Pattern {
    mul([polynomial(x), function_power("csc", x, "n")])
}

fn linear_secant_tangent_pattern(x: &Symbol) -> Pattern {
    mul([
        polynomial(x),
        function_power("sec", x, "n"),
        call("tan", affine(x)),
    ])
}

fn linear_cosecant_cotangent_pattern(x: &Symbol) -> Pattern {
    mul([
        polynomial(x),
        function_power("csc", x, "n"),
        call("cot", affine(x)),
    ])
}

fn sine_cosine_powers(input: &RuleInput<'_>) -> Option<RulePlan> {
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
    let sine = unary("sin", u.clone());
    let cosine = unary("cos", u);
    if p == 1 {
        let denominator = Expr::mul([b.clone(), Expr::integer(n + 1)]);
        let primitive = ratio(
            Expr::mul([factor_power(&polynomial, m), factor_power(&sine, n + 1)]),
            denominator.clone(),
        )?;
        let weight = ratio(Expr::mul([neg(d.clone()), Expr::integer(m)]), denominator)?;
        let child = Expr::mul([factor_power(&polynomial, m - 1), factor_power(&sine, n + 1)]);
        return Some(RulePlan::new(primitive).with_integral(weight, child));
    }
    let total = n + p;
    let denominator = Expr::mul([b.clone(), Expr::integer(total)]);
    let primitive = ratio(
        Expr::mul([
            factor_power(&polynomial, m),
            factor_power(&sine, n + 1),
            factor_power(&cosine, p - 1),
        ]),
        denominator.clone(),
    )?;
    let first_weight = ratio(Expr::mul([neg(d.clone()), Expr::integer(m)]), denominator)?;
    let first_child = Expr::mul([
        factor_power(&polynomial, m - 1),
        factor_power(&sine, n + 1),
        factor_power(&cosine, p - 1),
    ]);
    let second_child = Expr::mul([
        factor_power(&polynomial, m),
        factor_power(&sine, n),
        factor_power(&cosine, p - 2),
    ]);
    Some(
        RulePlan::new(primitive)
            .with_integral(first_weight, first_child)
            .with_integral(q(p - 1, total), second_child),
    )
}

fn sine_power(input: &RuleInput<'_>) -> Option<RulePlan> {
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
    let sine = unary("sin", u.clone());
    let cosine = unary("cos", u);
    if n == 1 {
        let primitive = ratio(
            Expr::mul([
                Expr::integer(-1),
                factor_power(&polynomial, m),
                cosine.clone(),
            ]),
            b.clone(),
        )?;
        let weight = ratio(Expr::mul([d.clone(), Expr::integer(m)]), b.clone())?;
        let child = Expr::mul([factor_power(&polynomial, m - 1), cosine]);
        return Some(RulePlan::new(primitive).with_integral(weight, child));
    }
    let denominator = Expr::mul([b.clone(), Expr::integer(n)]);
    let primitive = ratio(
        Expr::mul([
            Expr::integer(-1),
            factor_power(&polynomial, m),
            factor_power(&sine, n - 1),
            cosine.clone(),
        ]),
        denominator.clone(),
    )?;
    let first_weight = ratio(Expr::mul([d.clone(), Expr::integer(m)]), denominator)?;
    let first_child = Expr::mul([
        factor_power(&polynomial, m - 1),
        factor_power(&sine, n - 1),
        cosine,
    ]);
    let second_child = Expr::mul([factor_power(&polynomial, m), factor_power(&sine, n - 2)]);
    Some(
        RulePlan::new(primitive)
            .with_integral(first_weight, first_child)
            .with_integral(q(n - 1, n), second_child),
    )
}

fn cosine_power(input: &RuleInput<'_>) -> Option<RulePlan> {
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
    let sine = unary("sin", u.clone());
    let cosine = unary("cos", u);
    if n == 1 {
        let primitive = ratio(
            Expr::mul([factor_power(&polynomial, m), sine.clone()]),
            b.clone(),
        )?;
        let weight = ratio(Expr::mul([neg(d.clone()), Expr::integer(m)]), b.clone())?;
        let child = Expr::mul([factor_power(&polynomial, m - 1), sine]);
        return Some(RulePlan::new(primitive).with_integral(weight, child));
    }
    let denominator = Expr::mul([b.clone(), Expr::integer(n)]);
    let primitive = ratio(
        Expr::mul([
            factor_power(&polynomial, m),
            factor_power(&cosine, n - 1),
            sine.clone(),
        ]),
        denominator.clone(),
    )?;
    let first_weight = ratio(Expr::mul([neg(d.clone()), Expr::integer(m)]), denominator)?;
    let first_child = Expr::mul([
        factor_power(&polynomial, m - 1),
        factor_power(&cosine, n - 1),
        sine,
    ]);
    let second_child = Expr::mul([factor_power(&polynomial, m), factor_power(&cosine, n - 2)]);
    Some(
        RulePlan::new(primitive)
            .with_integral(first_weight, first_child)
            .with_integral(q(n - 1, n), second_child),
    )
}

fn tangent_secant_squared(input: &RuleInput<'_>) -> Option<RulePlan> {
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
    let tangent = unary("tan", u);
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

fn cotangent_cosecant_squared(input: &RuleInput<'_>) -> Option<RulePlan> {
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
    let cotangent = unary("cot", u);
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

fn secant_squared(input: &RuleInput<'_>) -> Option<RulePlan> {
    let (a, b) = linear_parts(input)?;
    let (c, d) = polynomial_parts(input)?;
    let x = input.x();
    let u = linear_expression(a, b, &x);
    let polynomial = linear_expression(&c, &d, &x);
    let tangent = unary("tan", u);
    let primitive = ratio(Expr::mul([polynomial, tangent.clone()]), b.clone())?;
    Some(RulePlan::new(primitive).with_integral(ratio(neg(d.clone()), b.clone())?, tangent))
}

fn cosecant_squared(input: &RuleInput<'_>) -> Option<RulePlan> {
    let (a, b) = linear_parts(input)?;
    let (c, d) = polynomial_parts(input)?;
    let x = input.x();
    let u = linear_expression(a, b, &x);
    let polynomial = linear_expression(&c, &d, &x);
    let cotangent = unary("cot", u);
    let primitive = ratio(
        Expr::mul([Expr::integer(-1), polynomial, cotangent.clone()]),
        b.clone(),
    )?;
    Some(RulePlan::new(primitive).with_integral(ratio(d.clone(), b.clone())?, cotangent))
}

fn tangent_even_power(input: &RuleInput<'_>) -> Option<RulePlan> {
    let n = integer_exponent(input, "n")?;
    if !(2..=MAX_POWER).contains(&n) || n % 2 != 0 {
        return None;
    }
    let (a, b) = linear_parts(input)?;
    let (c, d) = polynomial_parts(input)?;
    let x = input.x();
    let u = linear_expression(a, b, &x);
    let polynomial = linear_expression(&c, &d, &x);
    let anti = tangent_even_antiderivative(&u, n / 2);
    let primitive = ratio(Expr::mul([polynomial, anti.clone()]), b.clone())?;
    Some(RulePlan::new(primitive).with_integral(ratio(neg(d.clone()), b.clone())?, anti))
}

fn cotangent_even_power(input: &RuleInput<'_>) -> Option<RulePlan> {
    let n = integer_exponent(input, "n")?;
    if !(2..=MAX_POWER).contains(&n) || n % 2 != 0 {
        return None;
    }
    let (a, b) = linear_parts(input)?;
    let (c, d) = polynomial_parts(input)?;
    let x = input.x();
    let u = linear_expression(a, b, &x);
    let polynomial = linear_expression(&c, &d, &x);
    let anti = cotangent_even_antiderivative(&u, n / 2);
    let primitive = ratio(Expr::mul([polynomial, anti.clone()]), b.clone())?;
    Some(RulePlan::new(primitive).with_integral(ratio(neg(d.clone()), b.clone())?, anti))
}

fn secant_even_power(input: &RuleInput<'_>) -> Option<RulePlan> {
    let n = integer_exponent(input, "n")?;
    if !(2..=MAX_POWER).contains(&n) || n % 2 != 0 {
        return None;
    }
    let (a, b) = linear_parts(input)?;
    let (c, d) = polynomial_parts(input)?;
    let x = input.x();
    let u = linear_expression(a, b, &x);
    let polynomial = linear_expression(&c, &d, &x);
    let anti = secant_even_antiderivative(&u, n / 2);
    let primitive = ratio(Expr::mul([polynomial, anti.clone()]), b.clone())?;
    Some(RulePlan::new(primitive).with_integral(ratio(neg(d.clone()), b.clone())?, anti))
}

fn cosecant_even_power(input: &RuleInput<'_>) -> Option<RulePlan> {
    let n = integer_exponent(input, "n")?;
    if !(2..=MAX_POWER).contains(&n) || n % 2 != 0 {
        return None;
    }
    let (a, b) = linear_parts(input)?;
    let (c, d) = polynomial_parts(input)?;
    let x = input.x();
    let u = linear_expression(a, b, &x);
    let polynomial = linear_expression(&c, &d, &x);
    let anti = cosecant_even_antiderivative(&u, n / 2);
    let primitive = ratio(Expr::mul([polynomial, anti.clone()]), b.clone())?;
    Some(RulePlan::new(primitive).with_integral(ratio(neg(d.clone()), b.clone())?, anti))
}

fn secant_tangent_product(input: &RuleInput<'_>) -> Option<RulePlan> {
    let n = integer_exponent(input, "n")?;
    if !(1..=MAX_POWER).contains(&n) {
        return None;
    }
    let (a, b) = linear_parts(input)?;
    let (c, d) = polynomial_parts(input)?;
    let x = input.x();
    let u = linear_expression(a, b, &x);
    let polynomial = linear_expression(&c, &d, &x);
    let secant = unary("sec", u);
    let denominator = Expr::mul([b.clone(), Expr::integer(n)]);
    let primitive = ratio(
        Expr::mul([polynomial, factor_power(&secant, n)]),
        denominator.clone(),
    )?;
    Some(RulePlan::new(primitive).with_integral(
        ratio(neg(d.clone()), denominator)?,
        factor_power(&secant, n),
    ))
}

fn cosecant_cotangent_product(input: &RuleInput<'_>) -> Option<RulePlan> {
    let n = integer_exponent(input, "n")?;
    if !(1..=MAX_POWER).contains(&n) {
        return None;
    }
    let (a, b) = linear_parts(input)?;
    let (c, d) = polynomial_parts(input)?;
    let x = input.x();
    let u = linear_expression(a, b, &x);
    let polynomial = linear_expression(&c, &d, &x);
    let cosecant = unary("csc", u);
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
