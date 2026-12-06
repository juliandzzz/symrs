//! Affine inverse-trigonometric and inverse-hyperbolic primitives, including
//! monomial-weighted reductions `x^m f(a + b x)` for bounded `m`.
//!
//! The quadratic rule covers the elementary equal-scale family `a^2 c = 1` of
//! `atan(a x) / (x^2 + c)`. Other scales require complex dilogarithms, so the
//! real elementary table does not claim them.
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_core::{Expr, Symbol, pattern::Pattern};

use super::scalar::{binomial_coefficient, integer_exponent};
use super::shape::{
    add, affine, call, linear_parts, literal, mul, neg, pow, power, q, ratio, root, unary, variable,
};
use crate::{RuleInput, RulePlan};

const MAX_MONOMIAL_DEGREE: i64 = 8;

pub(super) const RULES: &[crate::CompiledRule] = &[
    crate::integ_rule!(
        "arctan-affine",
        470,
        |x| call("ArcTan", affine(x)),
        |input| integrate_inverse(input, arctan_correction)
    ),
    crate::integ_rule!(
        "arcsin-affine",
        470,
        |x| call("ArcSin", affine(x)),
        |input| integrate_inverse(input, arcsin_correction)
    ),
    crate::integ_rule!(
        "arccos-affine",
        470,
        |x| call("ArcCos", affine(x)),
        |input| integrate_inverse(input, arccos_correction)
    ),
    crate::integ_rule!(
        "arcsinh-affine",
        470,
        |x| call("ArcSinh", affine(x)),
        |input| integrate_inverse(input, arcsinh_correction)
    ),
    crate::integ_rule!(
        "arccosh-affine",
        470,
        |x| call("ArcCosh", affine(x)),
        |input| integrate_inverse(input, arccosh_correction)
    ),
    crate::integ_rule!(
        "arctanh-affine",
        470,
        |x| call("ArcTanh", affine(x)),
        |input| integrate_inverse(input, arctanh_correction)
    ),
    crate::integ_rule!(
        "monomial-times-arctan-affine",
        660,
        |x| monomial_inverse_pattern(x, "ArcTan"),
        |input| monomial_inverse(input, InverseKind::Arctan)
    ),
    crate::integ_rule!(
        "monomial-times-arcsin-affine",
        660,
        |x| monomial_inverse_pattern(x, "ArcSin"),
        |input| monomial_inverse(input, InverseKind::ArcSin)
    ),
    crate::integ_rule!(
        "monomial-times-arccos-affine",
        660,
        |x| monomial_inverse_pattern(x, "ArcCos"),
        |input| monomial_inverse(input, InverseKind::ArcCos)
    ),
    crate::integ_rule!(
        "monomial-times-arcsinh-affine",
        660,
        |x| monomial_inverse_pattern(x, "ArcSinh"),
        |input| monomial_inverse(input, InverseKind::ArcSinh)
    ),
    crate::integ_rule!(
        "monomial-times-arccosh-affine",
        660,
        |x| monomial_inverse_pattern(x, "ArcCosh"),
        |input| monomial_inverse(input, InverseKind::ArcCosh)
    ),
    crate::integ_rule!(
        "monomial-times-arctanh-affine",
        660,
        |x| monomial_inverse_pattern(x, "ArcTanh"),
        |input| monomial_inverse(input, InverseKind::ArcTanh)
    ),
    crate::integ_rule!(
        "arctan-over-equal-scale-quadratic",
        640,
        arctan_over_quadratic_pattern,
        arctan_over_equal_scale_quadratic
    ),
];

fn integrate_inverse(input: &RuleInput<'_>, correction: fn(Expr) -> Expr) -> Option<RulePlan> {
    let (_, b) = linear_parts(input)?;
    let integrand = input.expression();
    let u = &integrand.children()[0];
    let primitive = Expr::add([
        Expr::mul([u.clone(), integrand.clone()]),
        correction(u.clone()),
    ]);
    Some(RulePlan::new(ratio(primitive, b.clone())?))
}

fn arctan_correction(u: Expr) -> Expr {
    Expr::mul([
        q(-1, 2),
        unary("log", Expr::add([Expr::integer(1), pow(u, 2)])),
    ])
}

fn arcsin_correction(u: Expr) -> Expr {
    root(Expr::add([Expr::integer(1), neg(pow(u, 2))]))
}

fn arccos_correction(u: Expr) -> Expr {
    neg(arcsin_correction(u))
}

fn arcsinh_correction(u: Expr) -> Expr {
    neg(root(Expr::add([Expr::integer(1), pow(u, 2)])))
}

fn arccosh_correction(u: Expr) -> Expr {
    neg(root(Expr::add([pow(u, 2), Expr::integer(-1)])))
}

fn arctanh_correction(u: Expr) -> Expr {
    Expr::mul([
        q(1, 2),
        unary("log", Expr::add([Expr::integer(1), neg(pow(u, 2))])),
    ])
}

fn monomial_inverse_pattern(symbol: &Symbol, function: &str) -> Pattern {
    mul([
        power(variable(symbol), Pattern::opt_pow_exp("m")),
        call(function, affine(symbol)),
    ])
}

fn arctan_over_quadratic_pattern(symbol: &Symbol) -> Pattern {
    mul([
        call(
            "ArcTan",
            mul([variable(symbol), Pattern::opt_mul_factor("a")]),
        ),
        power(
            add([
                power(variable(symbol), literal(2)),
                Pattern::opt_add_term("c"),
            ]),
            literal(-1),
        ),
    ])
}

fn arctan_over_equal_scale_quadratic(input: &RuleInput<'_>) -> Option<RulePlan> {
    let a = input.binding("a").as_rational()?.clone();
    let c = input.binding("c").as_rational()?.clone();
    if a.is_zero() || !(&a * &a * &c).is_one() {
        return None;
    }
    let argument = Expr::mul([input.x(), Expr::from_normalized_rational(a.clone())]);
    let angle = unary("ArcTan", argument);
    let coefficient = Expr::from_normalized_rational(a / BigRational::from_integer(2.into()));
    Some(RulePlan::new(Expr::mul([coefficient, pow(angle, 2)])))
}

#[derive(Clone, Copy)]
enum InverseKind {
    Arctan,
    ArcSin,
    ArcCos,
    ArcSinh,
    ArcCosh,
    ArcTanh,
}

fn monomial_inverse(input: &RuleInput<'_>, kind: InverseKind) -> Option<RulePlan> {
    let degree = integer_exponent(input, "m")?;
    if !(1..=MAX_MONOMIAL_DEGREE).contains(&degree) {
        return None;
    }
    let (offset, slope) = linear_parts(input)?;
    let u = Expr::add([offset.clone(), Expr::mul([slope.clone(), input.x()])]);
    let numerator = expanded_monomial(&u, degree, offset, kind)?;
    let denominator = int_power(slope.clone(), degree + 1)?;
    Some(RulePlan::new(ratio(numerator, denominator)?))
}

fn expanded_monomial(u: &Expr, degree: i64, offset: &Expr, kind: InverseKind) -> Option<Expr> {
    let primitives = inverse_primitives(u, degree, kind)?;
    (0..=degree)
        .map(|j| {
            let coefficient = Expr::integer(binomial_coefficient(degree, j));
            let shift = int_power(neg(offset.clone()), degree - j)?;
            Some(Expr::mul([
                coefficient,
                shift,
                primitives[j as usize].clone(),
            ]))
        })
        .sum()
}

fn inverse_primitives(u: &Expr, degree: i64, kind: InverseKind) -> Option<Vec<Expr>> {
    match kind {
        InverseKind::Arctan => arctan_primitives(u, degree),
        InverseKind::ArcSin | InverseKind::ArcCos => circular_primitives(u, degree, kind),
        InverseKind::ArcSinh => arcsinh_primitives(u, degree),
        InverseKind::ArcCosh => arccosh_primitives(u, degree),
        InverseKind::ArcTanh => arctanh_primitives(u, degree),
    }
}

fn arctan_primitives(u: &Expr, degree: i64) -> Option<Vec<Expr>> {
    let arctangent = unary("ArcTan", u.clone());
    let logarithm = unary("log", Expr::add([Expr::integer(1), pow(u.clone(), 2)]));
    let mut auxiliary = vec![arctangent.clone(), Expr::mul([q(1, 2), logarithm])];
    for n in 2..=degree + 1 {
        let power = int_power(u.clone(), n - 1)?;
        let term = ratio(power, Expr::integer(n - 1))?;
        let previous = auxiliary[(n - 2) as usize].clone();
        auxiliary.push(Expr::add([term, neg(previous)]));
    }
    let mut primitives = Vec::with_capacity((degree + 1) as usize);
    for j in 0..=degree {
        let boundary = Expr::mul([int_power(u.clone(), j + 1)?, arctangent.clone()]);
        let correction = auxiliary[(j + 1) as usize].clone();
        primitives.push(ratio(
            Expr::add([boundary, neg(correction)]),
            Expr::integer(j + 1),
        )?);
    }
    Some(primitives)
}

fn circular_primitives(u: &Expr, degree: i64, kind: InverseKind) -> Option<Vec<Expr>> {
    let inverse = match kind {
        InverseKind::ArcSin => unary("ArcSin", u.clone()),
        InverseKind::ArcCos => unary("ArcCos", u.clone()),
        _ => unreachable!("circular primitive kind"),
    };
    let radical = root(Expr::add([Expr::integer(1), neg(pow(u.clone(), 2))]));
    let radical_inverse = unary("ArcSin", u.clone());
    let mut auxiliary = vec![radical_inverse, neg(radical.clone())];
    for n in 2..=degree + 1 {
        let power = int_power(u.clone(), n - 1)?;
        let correction = ratio(Expr::mul([power, radical.clone()]), Expr::integer(n))?;
        let scaled = Expr::mul([
            Expr::from_normalized_rational(BigRational::new((n - 1).into(), n.into())),
            auxiliary[(n - 2) as usize].clone(),
        ]);
        auxiliary.push(Expr::add([scaled, neg(correction)]));
    }
    let mut primitives = Vec::with_capacity((degree + 1) as usize);
    for j in 0..=degree {
        let boundary = Expr::mul([int_power(u.clone(), j + 1)?, inverse.clone()]);
        let correction = auxiliary[(j + 1) as usize].clone();
        let correction = match kind {
            InverseKind::ArcSin => neg(correction),
            InverseKind::ArcCos => correction,
            _ => unreachable!("circular primitive kind"),
        };
        primitives.push(ratio(
            Expr::add([boundary, correction]),
            Expr::integer(j + 1),
        )?);
    }
    Some(primitives)
}

fn arcsinh_primitives(u: &Expr, degree: i64) -> Option<Vec<Expr>> {
    let inverse = unary("ArcSinh", u.clone());
    let radical = root(Expr::add([Expr::integer(1), pow(u.clone(), 2)]));
    let mut auxiliary = vec![inverse.clone(), radical.clone()];
    for n in 2..=degree + 1 {
        let power = int_power(u.clone(), n - 1)?;
        let boundary = ratio(Expr::mul([power, radical.clone()]), Expr::integer(n))?;
        let scaled = Expr::mul([
            Expr::from_normalized_rational(BigRational::new((n - 1).into(), n.into())),
            auxiliary[(n - 2) as usize].clone(),
        ]);
        auxiliary.push(Expr::add([boundary, neg(scaled)]));
    }
    let mut primitives = Vec::with_capacity((degree + 1) as usize);
    for j in 0..=degree {
        let boundary = Expr::mul([int_power(u.clone(), j + 1)?, inverse.clone()]);
        let correction = auxiliary[(j + 1) as usize].clone();
        primitives.push(ratio(
            Expr::add([boundary, neg(correction)]),
            Expr::integer(j + 1),
        )?);
    }
    Some(primitives)
}

fn arccosh_primitives(u: &Expr, degree: i64) -> Option<Vec<Expr>> {
    let inverse = unary("ArcCosh", u.clone());
    let radical = root(Expr::add([pow(u.clone(), 2), Expr::integer(-1)]));
    let mut auxiliary = vec![inverse.clone(), radical.clone()];
    for n in 2..=degree + 1 {
        let power = int_power(u.clone(), n - 1)?;
        let boundary = ratio(Expr::mul([power, radical.clone()]), Expr::integer(n))?;
        let scaled = Expr::mul([
            Expr::from_normalized_rational(BigRational::new((n - 1).into(), n.into())),
            auxiliary[(n - 2) as usize].clone(),
        ]);
        auxiliary.push(Expr::add([boundary, scaled]));
    }
    let mut primitives = Vec::with_capacity((degree + 1) as usize);
    for j in 0..=degree {
        let boundary = Expr::mul([int_power(u.clone(), j + 1)?, inverse.clone()]);
        let correction = auxiliary[(j + 1) as usize].clone();
        primitives.push(ratio(
            Expr::add([boundary, neg(correction)]),
            Expr::integer(j + 1),
        )?);
    }
    Some(primitives)
}

fn arctanh_primitives(u: &Expr, degree: i64) -> Option<Vec<Expr>> {
    let inverse = unary("ArcTanh", u.clone());
    let logarithm = unary("log", Expr::add([Expr::integer(1), neg(pow(u.clone(), 2))]));
    let mut auxiliary = vec![inverse.clone(), Expr::mul([q(-1, 2), logarithm])];
    for n in 2..=degree + 1 {
        let power = int_power(u.clone(), n - 1)?;
        let term = ratio(power, Expr::integer(-(n - 1)))?;
        let previous = auxiliary[(n - 2) as usize].clone();
        auxiliary.push(Expr::add([term, previous]));
    }
    let mut primitives = Vec::with_capacity((degree + 1) as usize);
    for j in 0..=degree {
        let boundary = Expr::mul([int_power(u.clone(), j + 1)?, inverse.clone()]);
        let correction = auxiliary[(j + 1) as usize].clone();
        primitives.push(ratio(
            Expr::add([boundary, neg(correction)]),
            Expr::integer(j + 1),
        )?);
    }
    Some(primitives)
}

fn int_power(base: Expr, exponent: i64) -> Option<Expr> {
    if exponent == 0 {
        Some(Expr::integer(1))
    } else {
        Expr::pow(base, exponent).ok()
    }
}
