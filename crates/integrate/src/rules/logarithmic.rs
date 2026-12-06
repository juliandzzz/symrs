//! Logarithms of real quadratics and monomial-weighted reductions.
//!
//! The quadratic descriptors split by exact discriminant: a negative
//! discriminant uses arctangent, a positive one logarithmic partial
//! fractions, and zero the repeated-root reciprocal. `log(x)^n / x^m` uses
//! the closed-form recurrence for `m >= 2`; the `m = 1` family belongs to
//! the exponential rules.
use std::cmp::Ordering;

use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use symrs_core::{Expr, ExprView, Symbol, pattern::Pattern};

use super::scalar::integer_exponent;
use super::shape::{add, call, capture, literal, mul, neg, power, ratio, unary, variable};
use crate::{RuleInput, RulePlan};

const MAX_MONOMIAL_DEGREE: i64 = 8;
const MAX_LOG_POWER: i64 = 12;

pub(super) const RULES: &[crate::CompiledRule] = &[
    crate::integ_rule!(
        "log-quadratic-irreducible",
        620,
        logarithm_of_quadratic_pattern,
        |input| logarithmic_quadratic(input, QuadraticKind::Irreducible)
    ),
    crate::integ_rule!(
        "log-quadratic-split",
        620,
        logarithm_of_quadratic_pattern,
        |input| logarithmic_quadratic(input, QuadraticKind::Split)
    ),
    crate::integ_rule!(
        "log-quadratic-repeated",
        620,
        logarithm_of_quadratic_pattern,
        |input| logarithmic_quadratic(input, QuadraticKind::Repeated)
    ),
    crate::integ_rule!(
        "monomial-times-log-quadratic-irreducible",
        660,
        monomial_times_log_quadratic_pattern,
        |input| monomial_log_quadratic(input, QuadraticKind::Irreducible)
    ),
    crate::integ_rule!(
        "monomial-times-log-quadratic-split",
        660,
        monomial_times_log_quadratic_pattern,
        |input| monomial_log_quadratic(input, QuadraticKind::Split)
    ),
    crate::integ_rule!(
        "monomial-times-log-quadratic-repeated",
        660,
        monomial_times_log_quadratic_pattern,
        |input| monomial_log_quadratic(input, QuadraticKind::Repeated)
    ),
    crate::integ_rule!(
        "log-power-over-monomial",
        640,
        log_power_over_monomial_pattern,
        log_power_over_monomial
    ),
];

fn quadratic_pattern(symbol: &Symbol) -> Pattern {
    Pattern::Capture {
        name: "quadratic".into(),
        pattern: Box::new(add([
            mul([
                power(variable(symbol), literal(2)),
                Pattern::opt_mul_factor("leading"),
            ]),
            Pattern::opt_add_term("lower"),
        ])),
    }
}

fn logarithm_of_quadratic_pattern(symbol: &Symbol) -> Pattern {
    call("log", quadratic_pattern(symbol))
}

fn monomial_times_log_quadratic_pattern(symbol: &Symbol) -> Pattern {
    mul([
        power(variable(symbol), Pattern::opt_pow_exp("m")),
        logarithm_of_quadratic_pattern(symbol),
    ])
}

fn log_power_over_monomial_pattern(symbol: &Symbol) -> Pattern {
    mul([
        power(variable(symbol), capture("m")),
        power(call("log", variable(symbol)), Pattern::opt_pow_exp("n")),
    ])
}

#[derive(Clone, Copy)]
enum QuadraticKind {
    Irreducible,
    Split,
    Repeated,
}

impl QuadraticKind {
    fn matches(self, quadratic: &Quadratic) -> bool {
        let discriminant = quadratic.discriminant();
        match self {
            Self::Irreducible => discriminant.is_negative() && quadratic.leading.is_positive(),
            Self::Split => discriminant.is_positive(),
            Self::Repeated => discriminant.is_zero() && quadratic.leading.is_positive(),
        }
    }
}

struct Quadratic {
    leading: BigRational,
    linear: BigRational,
    constant: BigRational,
}

impl Quadratic {
    fn discriminant(&self) -> BigRational {
        &self.linear * &self.linear
            - BigRational::from_integer(4.into()) * &self.leading * &self.constant
    }
}

fn quadratic_bindings(input: &RuleInput<'_>) -> Option<Quadratic> {
    let leading = input.binding("leading").as_rational()?.clone();
    if leading.is_zero() {
        return None;
    }
    let (linear, constant) = affine_coefficients(input, input.binding("lower"))?;
    Some(Quadratic {
        leading,
        linear,
        constant,
    })
}

fn affine_coefficients(
    input: &RuleInput<'_>,
    expression: &Expr,
) -> Option<(BigRational, BigRational)> {
    let terms: &[Expr] = match expression.view() {
        ExprView::Add(terms) => terms,
        _ => std::slice::from_ref(expression),
    };
    let mut coefficients = [BigRational::zero(), BigRational::zero()];
    for term in terms {
        let (degree, coefficient) = monomial_term(input, term)?;
        if degree > 1 {
            return None;
        }
        coefficients[degree] += coefficient;
    }
    Some((coefficients[1].clone(), coefficients[0].clone()))
}

fn monomial_term(input: &RuleInput<'_>, term: &Expr) -> Option<(usize, BigRational)> {
    let factors: &[Expr] = match term.view() {
        ExprView::Mul(factors) => factors,
        _ => std::slice::from_ref(term),
    };
    let mut degree = 0usize;
    let mut coefficient = BigRational::one();
    for factor in factors {
        if let Some(value) = factor.as_rational() {
            coefficient *= value;
            continue;
        }
        if factor.as_symbol() == Some(input.variable()) {
            degree = degree.checked_add(1)?;
            continue;
        }
        let ExprView::Pow { base, exponent } = factor.view() else {
            return None;
        };
        if base.as_symbol() != Some(input.variable()) {
            return None;
        }
        let exponent = exponent.to_i64()?;
        degree = degree.checked_add(usize::try_from(exponent).ok()?)?;
    }
    Some((degree, coefficient))
}

fn logarithmic_quadratic(input: &RuleInput<'_>, kind: QuadraticKind) -> Option<RulePlan> {
    let quadratic = quadratic_bindings(input)?;
    if !kind.matches(&quadratic) {
        return None;
    }
    let x = input.x();
    let value = quadratic_log_primitive(&x, input.binding("quadratic"), &quadratic)?;
    Some(RulePlan::new(value))
}

fn monomial_log_quadratic(input: &RuleInput<'_>, kind: QuadraticKind) -> Option<RulePlan> {
    let degree = integer_exponent(input, "m")?;
    if !(1..=MAX_MONOMIAL_DEGREE).contains(&degree) {
        return None;
    }
    let quadratic = quadratic_bindings(input)?;
    if !kind.matches(&quadratic) {
        return None;
    }
    let x = input.x();
    let value =
        monomial_log_quadratic_primitive(&x, input.binding("quadratic"), &quadratic, degree)?;
    Some(RulePlan::new(value))
}

fn quadratic_log_primitive(x: &Expr, quadratic: &Expr, coefficients: &Quadratic) -> Option<Expr> {
    let base = Expr::add([
        Expr::mul([x.clone(), unary("log", quadratic.clone())]),
        Expr::mul([Expr::integer(-2), x.clone()]),
        Expr::mul([
            rational(
                &(&coefficients.linear
                    / (BigRational::from_integer(2.into()) * &coefficients.leading)),
            ),
            Expr::log_abs(quadratic.clone()),
        ]),
    ]);
    let remainder = BigRational::from_integer(2.into()) * &coefficients.constant
        - &coefficients.linear * &coefficients.linear
            / (BigRational::from_integer(2.into()) * &coefficients.leading);
    let reciprocal = reciprocal_quadratic_primitive(x, coefficients)?;
    Some(Expr::add([
        base,
        Expr::mul([rational(&remainder), reciprocal]),
    ]))
}

fn monomial_log_quadratic_primitive(
    x: &Expr,
    quadratic: &Expr,
    coefficients: &Quadratic,
    degree: i64,
) -> Option<Expr> {
    let (quotient, remainder_linear, remainder_constant) = divide_numerator(coefficients, degree)?;
    let polynomial = polynomial_primitive(x, &quotient)?;
    let reciprocal = reciprocal_quadratic_primitive(x, coefficients)?;
    let two_leading = BigRational::from_integer(2.into()) * &coefficients.leading;
    let log_weight = &remainder_linear / &two_leading;
    let reciprocal_weight =
        &remainder_constant - &remainder_linear * &coefficients.linear / &two_leading;
    let remainder = Expr::add([
        Expr::mul([rational(&log_weight), Expr::log_abs(quadratic.clone())]),
        Expr::mul([rational(&reciprocal_weight), reciprocal]),
    ]);
    let boundary = Expr::mul([
        ratio(int_power(x.clone(), degree + 1)?, Expr::integer(degree + 1))?,
        unary("log", quadratic.clone()),
    ]);
    let integrated = Expr::add([polynomial, remainder]);
    Some(Expr::add([
        boundary,
        neg(ratio(integrated, Expr::integer(degree + 1))?),
    ]))
}

fn divide_numerator(
    coefficients: &Quadratic,
    degree: i64,
) -> Option<(Vec<BigRational>, BigRational, BigRational)> {
    let mut remaining = vec![BigRational::zero(); usize::try_from(degree).ok()? + 3];
    remaining[usize::try_from(degree + 2).ok()?] =
        BigRational::from_integer(2.into()) * &coefficients.leading;
    remaining[usize::try_from(degree + 1).ok()?] = coefficients.linear.clone();
    let mut quotient = vec![BigRational::zero(); usize::try_from(degree).ok()? + 1];
    for position in (2..remaining.len()).rev() {
        let factor = &remaining[position] / &coefficients.leading;
        let linear = &factor * &coefficients.linear;
        let constant = &factor * &coefficients.constant;
        quotient[position - 2] = factor;
        remaining[position] = BigRational::zero();
        remaining[position - 1] -= linear;
        remaining[position - 2] -= constant;
    }
    Some((quotient, remaining[1].clone(), remaining[0].clone()))
}

fn polynomial_primitive(x: &Expr, coefficients: &[BigRational]) -> Option<Expr> {
    coefficients
        .iter()
        .enumerate()
        .filter(|(_, coefficient)| !coefficient.is_zero())
        .map(|(degree, coefficient)| {
            let scale = BigRational::from_integer((degree + 1).into());
            Some(Expr::mul([
                rational(&(coefficient / scale)),
                int_power(x.clone(), i64::try_from(degree).ok()? + 1)?,
            ]))
        })
        .sum()
}

fn reciprocal_quadratic_primitive(x: &Expr, coefficients: &Quadratic) -> Option<Expr> {
    let discriminant = coefficients.discriminant();
    let linear = Expr::add([
        Expr::mul([Expr::integer(2), rational(&coefficients.leading), x.clone()]),
        rational(&coefficients.linear),
    ]);
    match discriminant.cmp(&BigRational::zero()) {
        Ordering::Greater => {
            let radical = rational_root(&discriminant);
            let argument = ratio(
                Expr::add([linear.clone(), neg(radical.clone())]),
                Expr::add([linear, radical.clone()]),
            )?;
            ratio(Expr::log_abs(argument), radical)
        }
        Ordering::Less => {
            let radical = rational_root(&-discriminant);
            let angle = ratio(linear, radical.clone())?;
            ratio(Expr::mul([Expr::integer(2), Expr::arctan(angle)]), radical)
        }
        Ordering::Equal => ratio(Expr::integer(-2), linear),
    }
}

fn rational(value: &BigRational) -> Expr {
    Expr::from_normalized_rational(value.clone())
}

fn rational_root(value: &BigRational) -> Expr {
    Expr::pow_rational(rational(value), BigRational::new(1.into(), 2.into()))
        .expect("positive rational square root")
}

fn log_power_over_monomial(input: &RuleInput<'_>) -> Option<RulePlan> {
    let exponent = integer_exponent(input, "m")?;
    let monomial_power = exponent.checked_neg()?;
    if monomial_power < 2 {
        return None;
    }
    let log_power = integer_exponent(input, "n")?;
    if !(0..=MAX_LOG_POWER).contains(&log_power) {
        return None;
    }
    let x = input.x();
    let logarithm = unary("log", x.clone());
    let mut sum = Expr::integer(0);
    let mut coefficient = BigRational::from_integer((-1).into())
        / BigRational::from_integer((monomial_power - 1).into());
    for remaining in (0..=log_power).rev() {
        sum += Expr::mul([
            rational(&coefficient),
            int_power(logarithm.clone(), remaining)?,
        ]);
        coefficient *= BigRational::from_integer(remaining.into())
            / BigRational::from_integer((monomial_power - 1).into());
    }
    Some(RulePlan::new(Expr::mul([
        int_power(x, 1 - monomial_power)?,
        sum,
    ])))
}

fn int_power(base: Expr, exponent: i64) -> Option<Expr> {
    if exponent == 0 {
        Some(Expr::integer(1))
    } else {
        Expr::pow(base, exponent).ok()
    }
}
