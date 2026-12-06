//! Curated static RUBI chapters 2, 3, and 5 over real elementary branches.
//!
//! Source anchors in the read-only MIT `Rubi/IntegrationRules` tree:
//!
//! - `2 Exponentials/2.3 Miscellaneous exponentials.m`: `F^(c (a+b x))^n`,
//!   affine exponential polynomials, and binomial powers of an affine exponent.
//! - `3 Logarithms/3.1.4 (f x)^m (d+e x^r)^q (a+b log(c x^n))^p.m` and
//!   `3.1.5 u (a+b log(c x^n))^p.m`: polynomial-weighted affine log powers.
//! - `5 Inverse trig functions/5.1.1 (a+b arcsin(c x))^n.m` through
//!   `5.3.2 (d x)^m (a+b arctan(c x^n))^p.m`: powers and polynomial
//!   weights of affine inverse circular functions.
//!
//! Real-domain conventions match the rest of the crate: logarithms are
//! principal real logarithms on positive arguments, and inverse sine/cosine
//! formulas use the principal branch on `[-1, 1]`. Primitive identities that
//! need a wider branch (complex logarithms or dilogarithms) are not declared;
//! the corpus exercises only arguments inside the claimed real domains.
use num_rational::BigRational;
use num_traits::{ToPrimitive, Zero};
use symrs_core::{Expr, Symbol, pattern::Pattern};

use super::super::scalar::{binomial_coefficient, integer_exponent};
use super::super::shape::{
    add as pattern_add, affine, affine_named, call, capture, linear_parts, linear_parts_named,
    literal, mul as pattern_mul, neg, power as pattern_power, ratio, root, unary, variable,
};
use crate::{RuleInput, RulePlan};

const MAX_POLYNOMIAL_DEGREE: i64 = 8;
const MAX_LOG_POWER: i64 = 6;
const MAX_ROOT_DEGREE: i64 = 6;

pub(super) const RULES: &[crate::CompiledRule] = &[
    crate::integ_rule!(
        "rubi-2-curated-exp-power",
        485,
        exp_power_pattern,
        exp_power
    ),
    crate::integ_rule!(
        "rubi-2-curated-exp-binomial-power",
        480,
        exp_binomial_power_pattern,
        exp_binomial_power
    ),
    crate::integ_rule!(
        "rubi-2-curated-exp-affine-polynomial",
        645,
        exp_affine_polynomial_pattern,
        exp_affine_polynomial
    ),
    crate::integ_rule!(
        "rubi-3-curated-log-affine-polynomial",
        635,
        log_affine_polynomial_pattern,
        log_affine_polynomial
    ),
    crate::integ_rule!(
        "rubi-3-curated-monomial-log-binomial",
        630,
        monomial_log_binomial_pattern,
        monomial_log_binomial
    ),
    crate::integ_rule!(
        "rubi-5-curated-arctan-affine-polynomial",
        655,
        arctan_affine_polynomial_pattern,
        arctan_affine_polynomial
    ),
    crate::integ_rule!(
        "rubi-5-curated-arcsin-affine-power",
        465,
        |x| inverse_circular_power_pattern(x, "ArcSin"),
        |input| inverse_circular_power(input, true)
    ),
    crate::integ_rule!(
        "rubi-5-curated-arccos-affine-power",
        465,
        |x| inverse_circular_power_pattern(x, "ArcCos"),
        |input| inverse_circular_power(input, false)
    ),
    crate::integ_rule!(
        "rubi-5-curated-arcsin-affine-polynomial",
        655,
        |x| inverse_circular_polynomial_pattern(x, "ArcSin"),
        |input| inverse_circular_polynomial(input, true)
    ),
    crate::integ_rule!(
        "rubi-5-curated-arccos-affine-polynomial",
        655,
        |x| inverse_circular_polynomial_pattern(x, "ArcCos"),
        |input| inverse_circular_polynomial(input, false)
    ),
    crate::integ_rule!(
        "rubi-5-curated-arcsin-chain-power",
        650,
        |x| inverse_circular_chain_pattern(x, "ArcSin"),
        |input| inverse_circular_chain_power(input, true)
    ),
    crate::integ_rule!(
        "rubi-5-curated-arccos-chain-power",
        650,
        |x| inverse_circular_chain_pattern(x, "ArcCos"),
        |input| inverse_circular_chain_power(input, false)
    ),
];

// Chapter 2: exponentials.

fn exp_power_pattern(x: &Symbol) -> Pattern {
    pattern_power(call("exp", affine(x)), capture("p"))
}

fn exp_power(input: &RuleInput<'_>) -> Option<RulePlan> {
    let p = input.binding("p").as_rational()?.clone();
    if p.is_zero() {
        return Some(RulePlan::new(input.x()));
    }
    let (a, b) = linear_parts(input)?;
    let exponential = unary("exp", affine_value(a, b, &input.x()));
    Some(RulePlan::new(ratio(
        exact_power(&exponential, &p)?,
        Expr::mul([rational(p.clone()), b.clone()]),
    )?))
}

fn exp_binomial_power_pattern(x: &Symbol) -> Pattern {
    pattern_power(
        pattern_add([
            pattern_mul([call("exp", affine(x)), Pattern::opt_mul_factor("factor")]),
            Pattern::opt_add_term("constant"),
        ]),
        capture("p"),
    )
}

fn exp_binomial_power(input: &RuleInput<'_>) -> Option<RulePlan> {
    let p = integer_exponent(input, "p")?;
    if !(2..=10).contains(&p) {
        return None;
    }
    let (a, b) = linear_parts(input)?;
    let constant = input.binding("constant");
    let factor = input.binding("factor");
    if factor == &Expr::integer(0) || !input.is_constant(constant) || !input.is_constant(factor) {
        return None;
    }
    let x = input.x();
    let u = affine_value(a, b, &x);
    let mut terms = Vec::with_capacity((p + 1) as usize);
    for k in 0..=p {
        let coefficient = Expr::mul([
            Expr::integer(binomial_coefficient(p, k)),
            int_power(constant, p - k)?,
            int_power(factor, k)?,
        ]);
        if k == 0 {
            terms.push(Expr::mul([coefficient, x.clone()]));
        } else {
            let exponential = unary("exp", Expr::mul([Expr::integer(k), u.clone()]));
            terms.push(ratio(
                Expr::mul([coefficient, exponential]),
                Expr::mul([Expr::integer(k), b.clone()]),
            )?);
        }
    }
    Some(RulePlan::new(Expr::add(terms)))
}

fn exp_affine_polynomial_pattern(x: &Symbol) -> Pattern {
    pattern_mul([
        pattern_power(affine_named(x, "c", "d"), Pattern::opt_pow_exp("m")),
        call("exp", affine_named(x, "a", "b")),
    ])
}

fn exp_affine_polynomial(input: &RuleInput<'_>) -> Option<RulePlan> {
    let m = integer_exponent(input, "m")?;
    if !(1..=MAX_POLYNOMIAL_DEGREE).contains(&m) {
        return None;
    }
    let (a, b) = linear_parts_named(input, "a", "b")?;
    let (c, d) = linear_parts_named(input, "c", "d")?;
    let x = input.x();
    let u = affine_value(c, d, &x);
    let exponential = unary("exp", affine_value(a, b, &x));
    let primitive = ratio(
        Expr::mul([int_power(&u, m)?, exponential.clone()]),
        b.clone(),
    )?;
    let weight = ratio(Expr::mul([Expr::integer(-m), d.clone()]), b.clone())?;
    Some(
        RulePlan::new(primitive)
            .with_integral(weight, Expr::mul([int_power(&u, m - 1)?, exponential])),
    )
}

// Chapter 3: logarithms.

fn log_affine_polynomial_pattern(x: &Symbol) -> Pattern {
    pattern_mul([
        pattern_power(affine_named(x, "c", "d"), Pattern::opt_pow_exp("m")),
        pattern_power(
            call("log", affine_named(x, "a", "b")),
            Pattern::opt_pow_exp("n"),
        ),
    ])
}

fn log_affine_polynomial(input: &RuleInput<'_>) -> Option<RulePlan> {
    let m = integer_exponent(input, "m")?;
    let n = integer_exponent(input, "n")?;
    if !(1..=MAX_POLYNOMIAL_DEGREE).contains(&m) || !(1..=MAX_LOG_POWER).contains(&n) {
        return None;
    }
    let (a, b) = linear_parts_named(input, "a", "b")?;
    let (c, d) = linear_parts_named(input, "c", "d")?;
    let x = input.x();
    let t = affine_value(a, b, &x);
    let logarithm = unary("log", t.clone());
    let offset = Expr::add([
        Expr::mul([c.clone(), b.clone()]),
        neg(Expr::mul([d.clone(), a.clone()])),
    ]);
    let denominator = int_power(b, m)?;
    let mut sum = Expr::integer(0);
    for k in 0..=m {
        let coefficient = ratio(
            Expr::mul([
                Expr::integer(binomial_coefficient(m, k)),
                int_power(&offset, m - k)?,
                int_power(d, k)?,
            ]),
            denominator.clone(),
        )?;
        let moment = logarithm_moment(&t, &logarithm, k, n)?;
        sum += Expr::mul([coefficient, moment]);
    }
    Some(RulePlan::new(ratio(sum, b.clone())?))
}

fn logarithm_moment(t: &Expr, logarithm: &Expr, k: i64, n: i64) -> Option<Expr> {
    let t_power = int_power(t, k + 1)?;
    let scale = BigRational::from_integer((k + 1).into());
    let mut coefficient = scale.recip();
    let mut sum = Expr::integer(0);
    for j in 0..=n {
        sum += Expr::mul([
            rational(coefficient.clone()),
            t_power.clone(),
            int_power(logarithm, n - j)?,
        ]);
        coefficient = -coefficient * BigRational::from_integer((n - j).into()) / scale.clone();
    }
    Some(sum)
}

fn monomial_log_binomial_pattern(x: &Symbol) -> Pattern {
    pattern_mul([
        pattern_power(variable(x), Pattern::opt_pow_exp("m")),
        call(
            "log",
            pattern_add([
                pattern_mul([
                    pattern_power(variable(x), Pattern::opt_pow_exp("n")),
                    Pattern::opt_mul_factor("b"),
                ]),
                Pattern::opt_add_term("a"),
            ]),
        ),
    ])
}

fn monomial_log_binomial(input: &RuleInput<'_>) -> Option<RulePlan> {
    let n = integer_exponent(input, "n")?;
    let m = integer_exponent(input, "m")?;
    if !(2..=MAX_ROOT_DEGREE).contains(&n) || !(0..=12).contains(&m) {
        return None;
    }
    if (m + 1).rem_euclid(n) != 0 {
        return None;
    }
    let degree = (m + 1) / n;
    if !(1..=4).contains(&degree) {
        return None;
    }
    let a = input.binding("a");
    let b = input.binding("b");
    if b == &Expr::integer(0) || !input.is_constant(a) || !input.is_constant(b) {
        return None;
    }
    let x = input.x();
    let t = int_power(&x, n)?;
    let ratio_offset = ratio(a.clone(), b.clone())?;
    let denominator = Expr::add([a.clone(), Expr::mul([b.clone(), t.clone()])]);
    let mut polynomial = Expr::integer(0);
    let mut negative_ratio_power = Expr::integer(1);
    for j in 0..degree {
        let term = ratio(
            Expr::mul([negative_ratio_power.clone(), int_power(&t, degree - j)?]),
            Expr::integer(degree - j),
        )?;
        polynomial += term;
        negative_ratio_power *= neg(ratio_offset.clone());
    }
    let auxiliary = ratio(
        Expr::add([
            polynomial,
            Expr::mul([negative_ratio_power, Expr::log_abs(denominator.clone())]),
        ]),
        b.clone(),
    )?;
    let boundary = ratio(
        Expr::mul([int_power(&x, m + 1)?, unary("log", denominator)]),
        Expr::integer(m + 1),
    )?;
    let correction = ratio(Expr::mul([b.clone(), auxiliary]), Expr::integer(m + 1))?;
    Some(RulePlan::new(Expr::add([boundary, neg(correction)])))
}

// Chapter 5: inverse circular functions.

fn arctan_affine_polynomial_pattern(x: &Symbol) -> Pattern {
    pattern_mul([
        pattern_power(affine_named(x, "c", "d"), Pattern::opt_pow_exp("m")),
        call("ArcTan", affine_named(x, "a", "b")),
    ])
}

fn arctan_affine_polynomial(input: &RuleInput<'_>) -> Option<RulePlan> {
    let m = integer_exponent(input, "m")?;
    if !(1..=MAX_POLYNOMIAL_DEGREE).contains(&m) {
        return None;
    }
    let (a, b) = linear_parts_named(input, "a", "b")?;
    let (c, d) = linear_parts_named(input, "c", "d")?;
    let x = input.x();
    let t = affine_value(a, b, &x);
    let offset = Expr::add([
        Expr::mul([c.clone(), b.clone()]),
        neg(Expr::mul([d.clone(), a.clone()])),
    ]);
    let denominator = int_power(b, m)?;
    let mut sum = Expr::integer(0);
    for k in 0..=m {
        let coefficient = ratio(
            Expr::mul([
                Expr::integer(binomial_coefficient(m, k)),
                int_power(&offset, m - k)?,
                int_power(d, k)?,
            ]),
            denominator.clone(),
        )?;
        sum += Expr::mul([coefficient, arctan_moment(&t, k)?]);
    }
    Some(RulePlan::new(ratio(sum, b.clone())?))
}

fn arctan_moment(t: &Expr, k: i64) -> Option<Expr> {
    let n = k + 1;
    let arctangent = unary("ArcTan", t.clone());
    let boundary = ratio(
        Expr::mul([int_power(t, n)?, arctangent.clone()]),
        Expr::integer(n),
    )?;
    let mut polynomial = Expr::integer(0);
    for j in 0..n / 2 {
        let sign = if j % 2 == 0 { 1 } else { -1 };
        let term = ratio(
            Expr::mul([Expr::integer(sign), int_power(t, n - 1 - 2 * j)?]),
            Expr::integer(n - 1 - 2 * j),
        )?;
        polynomial += term;
    }
    let remainder = if n % 2 == 0 {
        arctangent
    } else {
        ratio(
            unary("log", Expr::add([Expr::integer(1), int_power(t, 2)?])),
            Expr::integer(2),
        )?
    };
    let sign = if (n / 2) % 2 == 0 { 1 } else { -1 };
    polynomial += Expr::mul([Expr::integer(sign), remainder]);
    Some(Expr::add([
        boundary,
        neg(ratio(polynomial, Expr::integer(n))?),
    ]))
}

fn inverse_circular_power_pattern(x: &Symbol, name: &str) -> Pattern {
    pattern_power(call(name, affine(x)), Pattern::opt_pow_exp("n"))
}

fn inverse_circular_power(input: &RuleInput<'_>, sine: bool) -> Option<RulePlan> {
    let n = integer_exponent(input, "n")?;
    if !(1..=MAX_ROOT_DEGREE).contains(&n) {
        return None;
    }
    let (a, b) = linear_parts(input)?;
    let x = input.x();
    let t = affine_value(a, b, &x);
    let inverse = unary(if sine { "ArcSin" } else { "ArcCos" }, t.clone());
    let square_root = root(Expr::add([Expr::integer(1), neg(int_power(&t, 2)?)]));
    let (sinus, cosine) = if sine {
        (t.clone(), square_root)
    } else {
        (square_root, t.clone())
    };
    let (sine_moment, cosine_moment) = sine_cosine_moments(&inverse, &sinus, &cosine, n - 1)?;
    let correction = if sine { sine_moment } else { cosine_moment };
    Some(RulePlan::new(ratio(
        Expr::add([
            Expr::mul([t, int_power(&inverse, n)?]),
            neg(Expr::mul([Expr::integer(n), correction])),
        ]),
        b.clone(),
    )?))
}

fn sine_cosine_moments(
    argument: &Expr,
    sinus: &Expr,
    cosine: &Expr,
    degree: i64,
) -> Option<(Expr, Expr)> {
    let mut sine_moment = neg(cosine.clone());
    let mut cosine_moment = sinus.clone();
    for k in 1..=degree {
        let next_sine = Expr::add([
            neg(Expr::mul([int_power(argument, k)?, cosine.clone()])),
            Expr::mul([Expr::integer(k), cosine_moment.clone()]),
        ]);
        let next_cosine = Expr::add([
            Expr::mul([int_power(argument, k)?, sinus.clone()]),
            neg(Expr::mul([Expr::integer(k), sine_moment.clone()])),
        ]);
        sine_moment = next_sine;
        cosine_moment = next_cosine;
    }
    Some((sine_moment, cosine_moment))
}

fn inverse_circular_polynomial_pattern(x: &Symbol, name: &str) -> Pattern {
    pattern_mul([
        pattern_power(affine_named(x, "c", "d"), Pattern::opt_pow_exp("m")),
        call(name, affine_named(x, "a", "b")),
    ])
}

fn inverse_circular_polynomial(input: &RuleInput<'_>, sine: bool) -> Option<RulePlan> {
    let m = integer_exponent(input, "m")?;
    if !(1..=5).contains(&m) {
        return None;
    }
    let (a, b) = linear_parts_named(input, "a", "b")?;
    let (c, d) = linear_parts_named(input, "c", "d")?;
    let x = input.x();
    let t = affine_value(a, b, &x);
    let inverse = unary(if sine { "ArcSin" } else { "ArcCos" }, t.clone());
    let offset = Expr::add([
        Expr::mul([c.clone(), b.clone()]),
        neg(Expr::mul([d.clone(), a.clone()])),
    ]);
    let denominator = int_power(b, m)?;
    let mut sum = Expr::integer(0);
    for k in 0..=m {
        let coefficient = ratio(
            Expr::mul([
                Expr::integer(binomial_coefficient(m, k)),
                int_power(&offset, m - k)?,
                int_power(d, k)?,
            ]),
            denominator.clone(),
        )?;
        let moment = inverse_circular_moment(&t, &inverse, k, sine)?;
        sum += Expr::mul([coefficient, moment]);
    }
    Some(RulePlan::new(ratio(sum, b.clone())?))
}

fn inverse_circular_moment(t: &Expr, inverse: &Expr, k: i64, sine: bool) -> Option<Expr> {
    let n = k + 1;
    let boundary = ratio(
        Expr::mul([int_power(t, n)?, inverse.clone()]),
        Expr::integer(n),
    )?;
    let integral = reciprocal_square_root_moment(t, n)?;
    let sign = if sine { -1 } else { 1 };
    Some(Expr::add([
        boundary,
        Expr::mul([Expr::integer(sign), ratio(integral, Expr::integer(n))?]),
    ]))
}

fn reciprocal_square_root_moment(t: &Expr, n: i64) -> Option<Expr> {
    if n == 0 {
        return Some(unary("ArcSin", t.clone()));
    }
    let square_root = root(Expr::add([Expr::integer(1), neg(int_power(t, 2)?)]));
    if n == 1 {
        return Some(neg(square_root));
    }
    let mut before_previous = unary("ArcSin", t.clone());
    let mut previous = neg(square_root.clone());
    for k in 2..=n {
        let next = ratio(
            Expr::add([
                neg(Expr::mul([int_power(t, k - 1)?, square_root.clone()])),
                Expr::mul([Expr::integer(k - 1), before_previous.clone()]),
            ]),
            Expr::integer(k),
        )?;
        before_previous = previous;
        previous = next;
    }
    Some(previous)
}

fn inverse_circular_chain_pattern(x: &Symbol, name: &str) -> Pattern {
    pattern_mul([
        pattern_power(
            pattern_add([
                Pattern::opt_add_term("offset"),
                pattern_mul([
                    call(name, affine_named(x, "a", "b")),
                    Pattern::opt_mul_factor("gain"),
                ]),
            ]),
            capture("p"),
        ),
        pattern_power(
            pattern_add([
                Pattern::opt_add_term("constant"),
                pattern_mul([
                    pattern_power(variable(x), literal(2)),
                    Pattern::opt_mul_factor("coefficient"),
                ]),
            ]),
            capture("q"),
        ),
    ])
}

fn inverse_circular_chain_power(input: &RuleInput<'_>, sine: bool) -> Option<RulePlan> {
    let p = integer_exponent(input, "p")?;
    if !(-8..=8).contains(&p) {
        return None;
    }
    let q = input.binding("q").as_rational()?;
    if q != &BigRational::new((-1).into(), 2.into()) {
        return None;
    }
    let (a, b) = linear_parts_named(input, "a", "b")?;
    if a != &Expr::integer(0) {
        return None;
    }
    let constant = input.binding("constant");
    let coefficient = input.binding("coefficient");
    let offset = input.binding("offset");
    let gain = input.binding("gain");
    if !input.is_constant(constant)
        || !input.is_constant(coefficient)
        || !input.is_constant(offset)
        || !input.is_constant(gain)
    {
        return None;
    }
    if !constant
        .as_rational()
        .is_some_and(|value| value > &BigRational::zero())
        || gain == &Expr::integer(0)
    {
        return None;
    }
    let expected = neg(Expr::mul([constant.clone(), int_power(b, 2)?]));
    if &expected != coefficient {
        return None;
    }
    let x = input.x();
    let inverse = unary(
        if sine { "ArcSin" } else { "ArcCos" },
        affine_value(a, b, &x),
    );
    let argument = Expr::add([offset.clone(), Expr::mul([gain.clone(), inverse])]);
    let scale = Expr::mul([gain.clone(), b.clone(), root(constant.clone())]);
    let sign = if sine { 1 } else { -1 };
    if p == -1 {
        return Some(RulePlan::new(ratio(
            Expr::mul([Expr::integer(sign), Expr::log_abs(argument)]),
            scale,
        )?));
    }
    let next = p + 1;
    Some(RulePlan::new(ratio(
        Expr::mul([
            Expr::integer(sign),
            exact_power(&argument, &BigRational::from_integer(next.into()))?,
        ]),
        Expr::mul([scale, Expr::integer(next)]),
    )?))
}

fn affine_value(offset: &Expr, slope: &Expr, x: &Expr) -> Expr {
    Expr::add([offset.clone(), Expr::mul([slope.clone(), x.clone()])])
}

fn exact_power(base: &Expr, exponent: &BigRational) -> Option<Expr> {
    if exponent.is_zero() {
        Some(Expr::integer(1))
    } else if exponent.is_integer() {
        Expr::pow(base.clone(), exponent.numer().to_i64()?).ok()
    } else {
        Expr::pow_rational(base.clone(), exponent.clone()).ok()
    }
}

fn int_power(base: &Expr, exponent: i64) -> Option<Expr> {
    if exponent == 0 {
        Some(Expr::integer(1))
    } else {
        Expr::pow(base.clone(), exponent).ok()
    }
}

fn rational(value: BigRational) -> Expr {
    Expr::from_normalized_rational(value)
}
