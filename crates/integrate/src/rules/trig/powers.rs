use symrs_core::{Expr, Symbol, pattern::Pattern};

use super::super::scalar::integer_exponent;
use super::super::shape::{affine, call, linear_parts, mul, neg, pow, power, q, ratio, unary};
use super::{Circular, factor_power};
use crate::{RuleInput, RulePlan};
use Circular::{Cos, Cot, Csc, Sec, Sin, Tan};

const MAX_UNIT_POWER: i64 = 16;

pub(super) fn same_argument_powers(x: &Symbol, first: Circular, second: Circular) -> Pattern {
    mul([
        power(call(first.name(), affine(x)), Pattern::opt_pow_exp("m")),
        power(call(second.name(), affine(x)), Pattern::opt_pow_exp("n")),
    ])
}

pub(super) fn sine_cosine_powers(x: &Symbol) -> Pattern {
    same_argument_powers(x, Sin, Cos)
}

pub(super) fn tangent_secant_powers(x: &Symbol, first: Circular, second: Circular) -> Pattern {
    same_argument_powers(x, first, second)
}

pub(super) fn secant_cosecant_powers(x: &Symbol) -> Pattern {
    same_argument_powers(x, Sec, Csc)
}

pub(super) fn sine_cosine(input: &RuleInput<'_>) -> Option<RulePlan> {
    let (m, n) = positive_exponents(input)?;
    let (a, b) = linear_parts(input)?;
    let u = Expr::add([a.clone(), Expr::mul([b.clone(), input.x()])]);
    let (sin, cos) = (Sin.at(&u), Cos.at(&u));
    if m == 1 {
        let primitive = ratio(
            Expr::mul([q(-1, n.checked_add(1)?), pow(cos, n + 1)]),
            b.clone(),
        )?;
        return Some(RulePlan::new(primitive));
    }
    let sum = m.checked_add(n)?;
    let primitive = ratio(
        Expr::mul([
            q(1, sum),
            pow(sin.clone(), m + 1),
            factor_power(&cos, n - 1),
        ]),
        b.clone(),
    )?;
    let plan = RulePlan::new(primitive);
    if n == 1 {
        Some(plan)
    } else {
        let child = Expr::mul([pow(sin, m), factor_power(&cos, n - 2)]);
        Some(plan.with_integral(q(n - 1, sum), child))
    }
}

pub(super) fn tangent_secant(
    input: &RuleInput<'_>,
    tangent: Circular,
    secant: Circular,
) -> Option<RulePlan> {
    let (m, n) = positive_exponents(input)?;
    let (a, b) = linear_parts(input)?;
    let u = Expr::add([a.clone(), Expr::mul([b.clone(), input.x()])]);
    let (tan, sec) = (tangent.at(&u), secant.at(&u));
    let sum = (m - 1).checked_add(n)?;
    let sign = if matches!(tangent, Tan) { 1 } else { -1 };
    let sec_power = pow(sec, n);
    let primitive = ratio(
        Expr::mul([q(sign, sum), factor_power(&tan, m - 1), sec_power.clone()]),
        b.clone(),
    )?;
    let plan = RulePlan::new(primitive);
    if m == 1 {
        Some(plan)
    } else {
        let child = Expr::mul([factor_power(&tan, m - 2), sec_power]);
        Some(plan.with_integral(q(1 - m, sum), child))
    }
}

pub(super) fn sin_cos_to_tan_sec(input: &RuleInput<'_>) -> Option<RulePlan> {
    let (m, n) = bridge_exponents(input, true, false)?;
    let (u, _, _) = affine_argument(input)?;
    let secant = m.checked_add(n)?.checked_neg()?;
    Some(RulePlan::integral(Expr::mul([
        factor_power(&Tan.at(&u), m),
        factor_power(&Sec.at(&u), secant),
    ])))
}

pub(super) fn sin_cos_to_cot_csc(input: &RuleInput<'_>) -> Option<RulePlan> {
    let (m, n) = bridge_exponents(input, false, true)?;
    let (u, _, _) = affine_argument(input)?;
    let cosecant = m.checked_add(n)?.checked_neg()?;
    Some(RulePlan::integral(Expr::mul([
        factor_power(&Cot.at(&u), n),
        factor_power(&Csc.at(&u), cosecant),
    ])))
}

pub(super) fn sin_cos_to_sec_csc(input: &RuleInput<'_>) -> Option<RulePlan> {
    let (m, n) = bridge_exponents(input, false, false)?;
    let (u, _, _) = affine_argument(input)?;
    let secant = n.checked_neg()?;
    let cosecant = m.checked_neg()?;
    Some(RulePlan::integral(Expr::mul([
        factor_power(&Sec.at(&u), secant),
        factor_power(&Csc.at(&u), cosecant),
    ])))
}

fn bridge_exponents(input: &RuleInput<'_>, positive: bool, negative: bool) -> Option<(i64, i64)> {
    let m = integer_exponent(input, "m")?;
    let n = integer_exponent(input, "n")?;
    let accepted = match (positive, negative) {
        (true, false) => m > 0 && n < 0,
        (false, true) => m < 0 && n > 0,
        (false, false) => m < 0 && n < 0,
        (true, true) => unreachable!("bridge accepts one sign pattern"),
    };
    accepted.then_some((m, n))
}

pub(super) fn signed_tangent_secant(
    input: &RuleInput<'_>,
    tangent: Circular,
    secant: Circular,
) -> Option<RulePlan> {
    let m = integer_exponent(input, "m")?;
    let n = integer_exponent(input, "n")?;
    if m <= 0 || n >= 0 {
        return None;
    }
    let (u, slope, _) = affine_argument(input)?;
    let sum = (m - 1).checked_add(n)?;
    if sum == 0 {
        return None;
    }
    let tan = tangent.at(&u);
    let sec = secant.at(&u);
    let sign = if matches!(tangent, Tan) { 1 } else { -1 };
    let primitive = if m == 1 {
        ratio(
            Expr::mul([Expr::integer(sign), pow(sec.clone(), n)]),
            Expr::integer(n),
        )?
    } else {
        ratio(
            Expr::mul([
                Expr::integer(sign),
                factor_power(&tan, m - 1),
                pow(sec.clone(), n),
            ]),
            Expr::integer(sum),
        )?
    };
    let plan = RulePlan::new(ratio(primitive, slope)?);
    if m == 1 {
        Some(plan)
    } else {
        let child = Expr::mul([factor_power(&tan, m - 2), pow(sec, n)]);
        Some(plan.with_integral(q(1 - m, sum), child))
    }
}

pub(super) fn unit_index_tangent_secant(
    input: &RuleInput<'_>,
    tangent: Circular,
    secant: Circular,
) -> Option<RulePlan> {
    let m = integer_exponent(input, "m")?;
    let n = integer_exponent(input, "n")?;
    if m <= 0 || m + n != 1 || m > MAX_UNIT_POWER {
        return None;
    }
    let (u, slope, _) = affine_argument(input)?;
    let primitive = if matches!(tangent, Tan) && matches!(secant, Sec) {
        tangent_unit_primitive(m, &u)?
    } else if matches!(tangent, Cot) && matches!(secant, Csc) {
        cotangent_unit_primitive(m, &u)?
    } else {
        return None;
    };
    Some(RulePlan::new(ratio(primitive, slope)?))
}

pub(super) fn tangent_secant_sign_bridge(input: &RuleInput<'_>) -> Option<RulePlan> {
    sign_bridge(input, Tan, Sec)
}

pub(super) fn cotangent_cosecant_sign_bridge(input: &RuleInput<'_>) -> Option<RulePlan> {
    sign_bridge(input, Cot, Csc)
}

fn sign_bridge(input: &RuleInput<'_>, first: Circular, second: Circular) -> Option<RulePlan> {
    let m = integer_exponent(input, "m")?;
    let n = integer_exponent(input, "n")?;
    if m >= 0 {
        return None;
    }
    let (u, _, _) = affine_argument(input)?;
    let (sin_exp, cos_exp) = if matches!(first, Tan) && matches!(second, Sec) {
        (m, m.checked_add(n)?.checked_neg()?)
    } else {
        (m.checked_add(n)?.checked_neg()?, m)
    };
    Some(RulePlan::integral(power_product(&u, sin_exp, cos_exp)))
}

pub(super) fn secant_cosecant(input: &RuleInput<'_>) -> Option<RulePlan> {
    let m = integer_exponent(input, "m")?;
    let n = integer_exponent(input, "n")?;
    if m < 1 || n < 1 || m > MAX_UNIT_POWER || n > MAX_UNIT_POWER {
        return None;
    }
    let (u, slope, _) = affine_argument(input)?;
    let sec = Sec.at(&u);
    let csc = Csc.at(&u);
    let plan = match (m, n) {
        (1, 1) => RulePlan::new(ratio(Expr::log_abs(unary("tan", u.clone())), slope)?),
        (1, 2) => RulePlan::new(ratio(
            Expr::add([
                Expr::log_abs(Expr::add([sec.clone(), unary("tan", u.clone())])),
                neg(csc.clone()),
            ]),
            slope,
        )?),
        (2, 1) => RulePlan::new(ratio(
            Expr::add([sec.clone(), Expr::log_abs(unary("tan", half(&u)))]),
            slope,
        )?),
        (2, 2) => RulePlan::new(ratio(
            Expr::add([unary("tan", u.clone()), neg(unary("cot", u.clone()))]),
            slope,
        )?),
        (1, _) => RulePlan::new(ratio(
            Expr::mul([q(1, 1 - n), pow(unary("sin", u.clone()), 1 - n)]),
            slope,
        )?)
        .with_integral(
            Expr::integer(1),
            Expr::mul([sec.clone(), factor_power(&csc, n - 2)]),
        ),
        (_, 1) => RulePlan::new(ratio(
            Expr::mul([q(1, m - 1), factor_power(&sec, m - 1)]),
            slope,
        )?)
        .with_integral(
            Expr::integer(1),
            Expr::mul([factor_power(&sec, m - 2), csc.clone()]),
        ),
        _ => RulePlan::new(Expr::integer(0))
            .with_integral(
                Expr::integer(1),
                Expr::mul([factor_power(&sec, m - 2), factor_power(&csc, n)]),
            )
            .with_integral(
                Expr::integer(1),
                Expr::mul([factor_power(&sec, m), factor_power(&csc, n - 2)]),
            ),
    };
    Some(plan)
}

pub(super) fn secant_cosecant_sign_bridge(input: &RuleInput<'_>) -> Option<RulePlan> {
    let m = integer_exponent(input, "m")?;
    let n = integer_exponent(input, "n")?;
    if m >= 0 && n >= 0 {
        return None;
    }
    let (u, _, _) = affine_argument(input)?;
    Some(RulePlan::integral(power_product(
        &u,
        n.checked_neg()?,
        m.checked_neg()?,
    )))
}

fn tangent_unit_primitive(m: i64, u: &Expr) -> Option<Expr> {
    let sin = Sin.at(u);
    let cos = Cos.at(u);
    if m % 2 == 0 {
        let k = m / 2;
        let mut value = Expr::log_abs(Expr::add([Sec.at(u), unary("tan", u.clone())]));
        for j in 1..=k {
            let mut inner = Expr::integer(0);
            for i in 0..j {
                let coefficient = signed_binomial(j - 1, i)?;
                inner += ratio(
                    Expr::mul([Expr::integer(coefficient), pow(sin.clone(), 2 * i + 1)]),
                    Expr::integer(2 * i + 1),
                )?;
            }
            value += Expr::mul([
                Expr::integer(binomial(k, j)?),
                q(if j % 2 == 0 { 1 } else { -1 }, 1),
                inner,
            ]);
        }
        Some(value)
    } else {
        let k = (m - 1) / 2;
        let mut value = neg(Expr::log_abs(cos.clone()));
        for j in 1..=k {
            let coefficient = binomial(k, j)?;
            let term = ratio(
                Expr::mul([Expr::integer(coefficient), pow(cos.clone(), 2 * j)]),
                Expr::integer(2 * j),
            )?;
            value += if j % 2 == 0 { neg(term) } else { term };
        }
        Some(value)
    }
}

fn cotangent_unit_primitive(n: i64, u: &Expr) -> Option<Expr> {
    let sin = Sin.at(u);
    let cos = Cos.at(u);
    if n % 2 == 0 {
        let k = n / 2;
        let mut value = Expr::log_abs(unary("tan", half(u)));
        for j in 1..=k {
            let mut inner = Expr::integer(0);
            for i in 0..j {
                let coefficient = signed_binomial(j - 1, i)?;
                inner += ratio(
                    Expr::mul([Expr::integer(coefficient), pow(cos.clone(), 2 * i + 1)]),
                    Expr::integer(2 * i + 1),
                )?;
            }
            let term = Expr::mul([
                Expr::integer(binomial(k, j)?),
                q(if j % 2 == 0 { 1 } else { -1 }, 1),
                inner,
            ]);
            value -= term;
        }
        Some(value)
    } else {
        let k = (n - 1) / 2;
        let mut value = Expr::log_abs(sin.clone());
        for j in 1..=k {
            let coefficient = binomial(k, j)?;
            let term = ratio(
                Expr::mul([Expr::integer(coefficient), pow(sin.clone(), 2 * j)]),
                Expr::integer(2 * j),
            )?;
            value += if j % 2 == 0 { term } else { neg(term) };
        }
        Some(value)
    }
}

fn signed_binomial(n: i64, k: i64) -> Option<i64> {
    let sign = if k % 2 == 0 { 1 } else { -1 };
    binomial(n, k)?.checked_mul(sign)
}

fn binomial(n: i64, k: i64) -> Option<i64> {
    if n < 0 || k < 0 || k > n {
        return None;
    }
    let k = k.min(n - k);
    let mut result = 1_i64;
    for i in 0..k {
        result = result.checked_mul(n - i)?.checked_div(i + 1)?;
    }
    Some(result)
}

fn power_product(argument: &Expr, sin_exp: i64, cos_exp: i64) -> Expr {
    Expr::mul([
        factor_power(&Sin.at(argument), sin_exp),
        factor_power(&Cos.at(argument), cos_exp),
    ])
}

fn affine_argument(input: &RuleInput<'_>) -> Option<(Expr, Expr, Expr)> {
    let (a, b) = linear_parts(input)?;
    let x = input.x();
    let u = Expr::add([a.clone(), Expr::mul([b.clone(), x.clone()])]);
    Some((u, b.clone(), x))
}

fn half(u: &Expr) -> Expr {
    Expr::mul([q(1, 2), u.clone()])
}

fn positive_exponents(input: &RuleInput<'_>) -> Option<(i64, i64)> {
    let m = integer_exponent(input, "m")?;
    let n = integer_exponent(input, "n")?;
    (m > 0 && n > 0).then_some((m, n))
}
