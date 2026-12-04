//! Shared pattern and primitive constructors for the curated RUBI chapter 4
//! and 6 polynomial-weighted rule modules.

use symrs_core::{Expr, Symbol, pattern::Pattern};

use super::super::scalar::binomial_coefficient;
use super::super::shape::{add, affine, call, mul, neg, pow, power, q, unary, variable};
use crate::RuleInput;

pub(super) const MAX_POWER: i64 = 8;

pub(super) fn polynomial(x: &Symbol) -> Pattern {
    add([
        mul([variable(x), Pattern::opt_mul_factor("d")]),
        Pattern::opt_add_term("c"),
    ])
}

pub(super) fn polynomial_power(x: &Symbol) -> Pattern {
    power(polynomial(x), Pattern::opt_pow_exp("m"))
}

pub(super) fn function_power(name: &str, x: &Symbol, exponent: &str) -> Pattern {
    power(call(name, affine(x)), Pattern::opt_pow_exp(exponent))
}

pub(super) fn linear_expression(offset: &Expr, slope: &Expr, x: &Expr) -> Expr {
    Expr::add([offset.clone(), Expr::mul([slope.clone(), x.clone()])])
}

pub(super) fn polynomial_parts(input: &RuleInput<'_>) -> Option<(Expr, Expr)> {
    let offset = input.binding("c");
    let slope = input.binding("d");
    (slope != &Expr::integer(0) && input.is_constant(offset) && input.is_constant(slope))
        .then(|| (offset.clone(), slope.clone()))
}

pub(super) fn factor_power(base: &Expr, exponent: i64) -> Expr {
    if exponent == 0 {
        Expr::integer(1)
    } else {
        pow(base.clone(), exponent)
    }
}

pub(super) fn tangent_even_antiderivative(u: &Expr, half_degree: i64) -> Expr {
    let tangent = unary("tan", u.clone());
    (1..=half_degree)
        .map(|j| {
            Expr::mul([
                q(if (half_degree - j) % 2 == 0 { 1 } else { -1 }, 2 * j - 1),
                pow(tangent.clone(), 2 * j - 1),
            ])
        })
        .chain([if half_degree % 2 == 1 {
            neg(u.clone())
        } else {
            u.clone()
        }])
        .sum()
}

pub(super) fn cotangent_even_antiderivative(u: &Expr, half_degree: i64) -> Expr {
    let cotangent = unary("cot", u.clone());
    (1..=half_degree)
        .map(|j| {
            Expr::mul([
                q(if (half_degree - j) % 2 == 0 { -1 } else { 1 }, 2 * j - 1),
                pow(cotangent.clone(), 2 * j - 1),
            ])
        })
        .chain([if half_degree % 2 == 1 {
            neg(u.clone())
        } else {
            u.clone()
        }])
        .sum()
}

pub(super) fn tanh_even_antiderivative(u: &Expr, half_degree: i64) -> Expr {
    let tangent = unary("tanh", u.clone());
    (1..=half_degree)
        .map(|j| Expr::mul([q(-1, 2 * j - 1), pow(tangent.clone(), 2 * j - 1)]))
        .chain([u.clone()])
        .sum()
}

pub(super) fn coth_even_antiderivative(u: &Expr, half_degree: i64) -> Expr {
    let cotangent = unary("coth", u.clone());
    (1..=half_degree)
        .map(|j| Expr::mul([q(-1, 2 * j - 1), pow(cotangent.clone(), 2 * j - 1)]))
        .chain([u.clone()])
        .sum()
}

pub(super) fn secant_even_antiderivative(u: &Expr, half_degree: i64) -> Expr {
    (0..=half_degree)
        .map(|j| {
            let coefficient = binomial_coefficient(half_degree, j);
            let power = if j == 0 {
                u.clone()
            } else {
                tangent_even_antiderivative(u, j)
            };
            Expr::mul([Expr::integer(coefficient), power])
        })
        .sum()
}

pub(super) fn cosecant_even_antiderivative(u: &Expr, half_degree: i64) -> Expr {
    (0..=half_degree)
        .map(|j| {
            let coefficient = binomial_coefficient(half_degree, j);
            let power = if j == 0 {
                u.clone()
            } else {
                cotangent_even_antiderivative(u, j)
            };
            Expr::mul([Expr::integer(coefficient), power])
        })
        .sum()
}

pub(super) fn sech_even_antiderivative(u: &Expr, half_degree: i64) -> Expr {
    (0..=half_degree)
        .map(|j| {
            let coefficient =
                binomial_coefficient(half_degree, j) * if j % 2 == 0 { 1 } else { -1 };
            let power = if j == 0 {
                u.clone()
            } else {
                tanh_even_antiderivative(u, j)
            };
            Expr::mul([Expr::integer(coefficient), power])
        })
        .sum()
}

pub(super) fn csch_even_antiderivative(u: &Expr, half_degree: i64) -> Expr {
    (0..=half_degree)
        .map(|j| {
            let parity = if (half_degree - j) % 2 == 0 { 1 } else { -1 };
            let coefficient = binomial_coefficient(half_degree, j) * parity;
            let power = if j == 0 {
                u.clone()
            } else {
                coth_even_antiderivative(u, j)
            };
            Expr::mul([Expr::integer(coefficient), power])
        })
        .sum()
}
