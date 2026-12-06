use num_traits::Zero;
use symrs_core::{Expr, Symbol, pattern::Pattern};

use super::scalar::integer_exponent;
use super::shape::{
    add, affine, affine_named, call, capture, linear_parts, linear_parts_named, literal, mul, neg,
    pow, power, q, ratio, unary, variable,
};
use crate::{RuleInput, RulePlan};

pub(super) const RULES: &[crate::CompiledRule] = &[
    crate::integ_rule!(
        "exp-times-sine-square",
        685,
        |x| exp_square_pattern(x, "sin"),
        |i| exp_square(i, true)
    ),
    crate::integ_rule!(
        "exp-times-cosine-square",
        685,
        |x| exp_square_pattern(x, "cos"),
        |i| exp_square(i, false)
    ),
    crate::integ_rule!(
        "exp-times-sinh-affine",
        680,
        |x| exp_trig_pattern(x, "sinh"),
        |i| exp_hyperbolic(i, true, false)
    ),
    crate::integ_rule!(
        "exp-times-cosh-affine",
        680,
        |x| exp_trig_pattern(x, "cosh"),
        |i| exp_hyperbolic(i, false, false)
    ),
    crate::integ_rule!(
        "exp-times-sinh-resonance",
        680,
        |x| exp_trig_pattern(x, "sinh"),
        |i| exp_hyperbolic(i, true, true)
    ),
    crate::integ_rule!(
        "exp-times-cosh-resonance",
        680,
        |x| exp_trig_pattern(x, "cosh"),
        |i| exp_hyperbolic(i, false, true)
    ),
    crate::integ_rule!("exp-over-affine-exp", 705, exp_with_exp_denominator, |i| {
        exp_quotient(i, Quotient::Log)
    }),
    crate::integ_rule!(
        "exp-over-affine-exp-power",
        705,
        exp_with_exp_denominator,
        |i| exp_quotient(i, Quotient::Power)
    ),
    crate::integ_rule!(
        "reciprocal-affine-exponential",
        610,
        reciprocal_exp_pattern,
        |i| reciprocal_exponential(i, true)
    ),
    crate::integ_rule!(
        "reciprocal-affine-exponential-power",
        610,
        reciprocal_exp_pattern,
        |i| reciprocal_exponential(i, false)
    ),
    crate::integ_rule!(
        "exp-times-sin-affine",
        680,
        |x| exp_trig_pattern(x, "sin"),
        |input| exp_trig(input, true)
    ),
    crate::integ_rule!(
        "exp-times-cos-affine",
        680,
        |x| exp_trig_pattern(x, "cos"),
        |input| exp_trig(input, false)
    ),
    crate::integ_rule!(
        "monomial-times-exp-affine",
        650,
        exp_monomial_pattern,
        exp_monomial
    ),
    crate::integ_rule!(
        "monomial-exp-sin-affine",
        690,
        |x| exp_trig_monomial_pattern(x, "sin"),
        |input| exp_trig_monomial(input, true)
    ),
    crate::integ_rule!(
        "monomial-exp-cos-affine",
        690,
        |x| exp_trig_monomial_pattern(x, "cos"),
        |input| exp_trig_monomial(input, false)
    ),
    crate::integ_rule!(
        "x-times-quadratic-exp-derivative",
        700,
        x_times_exp_quadratic_pattern,
        x_times_exp_quadratic
    ),
    crate::integ_rule!("exp-affine", 490, |x| call("exp", affine(x)), exp_affine),
    crate::integ_rule!("log-power-over-x", 680, log_over_x_pattern, log_over_x),
    crate::integ_rule!(
        "reciprocal-x-times-log-power",
        680,
        log_reciprocal_pattern,
        log_reciprocal
    ),
    crate::integ_rule!(
        "monomial-times-log-affine-power",
        640,
        log_monomial_pattern,
        log_monomial
    ),
    crate::integ_rule!("log-affine-power", 490, log_power_pattern, log_power),
];

fn exp_square_pattern(x: &Symbol, head: &str) -> Pattern {
    mul([
        call("exp", affine(x)),
        power(call(head, affine_named(x, "c", "d")), literal(2)),
    ])
}

fn exp_square(input: &RuleInput<'_>, sine: bool) -> Option<RulePlan> {
    let (a, b) = linear_parts(input)?;
    let (c, d) = linear_parts_named(input, "c", "d")?;
    let x = input.x();
    let u = affine_argument(a, b, &x);
    let v = Expr::add([
        Expr::mul([Expr::integer(2), c.clone()]),
        Expr::mul([Expr::integer(2), d.clone(), x]),
    ]);
    let exponential = unary("exp", u);
    Some(
        RulePlan::new(ratio(
            exponential.clone(),
            Expr::mul([Expr::integer(2), b.clone()]),
        )?)
        .with_integral(
            q(if sine { -1 } else { 1 }, 2),
            Expr::mul([exponential, unary("cos", v)]),
        ),
    )
}

fn exp_hyperbolic(input: &RuleInput<'_>, sine: bool, resonant: bool) -> Option<RulePlan> {
    let (a, b) = linear_parts(input)?;
    let (c, d) = linear_parts_named(input, "c", "d")?;
    let denominator = Expr::add([pow(b.clone(), 2), neg(pow(d.clone(), 2))]);
    if (denominator == Expr::integer(0)) != resonant {
        return None;
    }
    let x = input.x();
    if resonant {
        return Some(
            RulePlan::new(Expr::integer(0))
                .with_integral(
                    q(1, 2),
                    unary(
                        "exp",
                        affine_argument(
                            &Expr::add([a.clone(), c.clone()]),
                            &Expr::add([b.clone(), d.clone()]),
                            &x,
                        ),
                    ),
                )
                .with_integral(
                    q(if sine { -1 } else { 1 }, 2),
                    unary(
                        "exp",
                        affine_argument(
                            &Expr::add([a.clone(), neg(c.clone())]),
                            &Expr::add([b.clone(), neg(d.clone())]),
                            &x,
                        ),
                    ),
                ),
        );
    }
    let v = affine_argument(c, d, &x);
    let (main, cross) = if sine {
        ("sinh", "cosh")
    } else {
        ("cosh", "sinh")
    };
    let harmonic = Expr::add([
        Expr::mul([b.clone(), unary(main, v.clone())]),
        neg(Expr::mul([d.clone(), unary(cross, v)])),
    ]);
    Some(RulePlan::new(ratio(
        Expr::mul([unary("exp", affine_argument(a, b, &x)), harmonic]),
        denominator,
    )?))
}

fn affine_argument(offset: &Expr, slope: &Expr, x: &Expr) -> Expr {
    Expr::add([offset.clone(), Expr::mul([slope.clone(), x.clone()])])
}

fn reciprocal_exp_pattern(x: &Symbol) -> Pattern {
    power(
        add([
            mul([call("exp", affine(x)), Pattern::opt_mul_factor("factor")]),
            Pattern::opt_add_term("constant"),
        ]),
        capture("p"),
    )
}

fn exp_with_exp_denominator(x: &Symbol) -> Pattern {
    mul([
        call("exp", affine_named(x, "c", "d")),
        reciprocal_exp_pattern(x),
    ])
}

#[derive(Clone, Copy)]
enum Quotient {
    Log,
    Power,
}

fn exp_quotient(input: &RuleInput<'_>, kind: Quotient) -> Option<RulePlan> {
    let (a, b) = linear_parts(input)?;
    let (c, d) = linear_parts_named(input, "c", "d")?;
    let p = input.binding("p").as_rational()?;
    let next = p + num_rational::BigRational::from_integer(1.into());
    if b != d || next.is_zero() != matches!(kind, Quotient::Log) {
        return None;
    }
    let (constant, factor, denominator) = exp_denominator(input, a, b)?;
    if constant == &Expr::integer(0) {
        return None;
    }
    let shift = Expr::add([c.clone(), neg(a.clone())]);
    let scale = if shift == Expr::integer(0) {
        Expr::integer(1)
    } else {
        unary("exp", shift)
    };
    let primitive = if next.is_zero() {
        Expr::log_abs(denominator)
    } else {
        Expr::mul([
            Expr::from_normalized_rational(next.clone().recip()),
            Expr::pow_rational(denominator, next).ok()?,
        ])
    };
    Some(RulePlan::new(ratio(
        Expr::mul([scale, primitive]),
        Expr::mul([b.clone(), factor.clone()]),
    )?))
}

fn reciprocal_exponential(input: &RuleInput<'_>, first_order: bool) -> Option<RulePlan> {
    let p = integer_exponent(input, "p")?;
    if !(-24..=-1).contains(&p) || (p == -1) != first_order {
        return None;
    }
    let (a, b) = linear_parts(input)?;
    let (constant, factor, denominator) = exp_denominator(input, a, b)?;
    if constant == &Expr::integer(0) {
        let coefficient = pow(factor.clone(), p);
        let phase = affine_argument(
            &Expr::mul([Expr::integer(p), a.clone()]),
            &Expr::mul([Expr::integer(p), b.clone()]),
            &input.x(),
        );
        return Some(RulePlan::new(ratio(
            Expr::mul([coefficient, unary("exp", phase)]),
            Expr::mul([Expr::integer(p), b.clone()]),
        )?));
    }
    let ab = Expr::mul([constant.clone(), b.clone()]);
    if first_order {
        return Some(RulePlan::new(Expr::add([
            ratio(input.x(), constant.clone())?,
            neg(ratio(Expr::log_abs(denominator), ab)?),
        ])));
    }
    let lower = pow(denominator, p + 1);
    Some(
        RulePlan::new(ratio(
            lower.clone(),
            Expr::mul([Expr::integer(-p - 1), ab]),
        )?)
        .with_integral(pow(constant.clone(), -1), lower),
    )
}

fn exp_denominator<'a>(
    input: &'a RuleInput<'_>,
    offset: &Expr,
    slope: &Expr,
) -> Option<(&'a Expr, &'a Expr, Expr)> {
    let constant = input.binding("constant");
    let factor = input.binding("factor");
    if factor == &Expr::integer(0) || !input.is_constant(constant) || !input.is_constant(factor) {
        return None;
    }
    let exponential = unary("exp", affine_argument(offset, slope, &input.x()));
    let denominator = Expr::add([constant.clone(), Expr::mul([factor.clone(), exponential])]);
    Some((constant, factor, denominator))
}

fn exp_trig_pattern(x: &Symbol, head: &str) -> Pattern {
    mul([
        call("exp", affine(x)),
        call(head, affine_named(x, "c", "d")),
    ])
}

fn exp_trig(input: &RuleInput<'_>, sine: bool) -> Option<RulePlan> {
    let (a, b) = linear_parts(input)?;
    let (c, d) = linear_parts_named(input, "c", "d")?;
    let x = input.x();
    let u = Expr::add([a.clone(), Expr::mul([b.clone(), x.clone()])]);
    let v = Expr::add([c.clone(), Expr::mul([d.clone(), x])]);
    let sin = unary("sin", v.clone());
    let cos = unary("cos", v);
    let (same, cross) = if sine { (sin, neg(cos)) } else { (cos, sin) };
    let harmonic = Expr::add([Expr::mul([b.clone(), same]), Expr::mul([d.clone(), cross])]);
    let denominator = Expr::add([pow(b.clone(), 2), pow(d.clone(), 2)]);
    Some(RulePlan::new(ratio(
        Expr::mul([unary("exp", u), harmonic]),
        denominator,
    )?))
}

fn exp_monomial_pattern(x: &Symbol) -> Pattern {
    mul([
        power(variable(x), Pattern::opt_pow_exp("m")),
        call("exp", affine(x)),
    ])
}

fn exp_monomial(input: &RuleInput<'_>) -> Option<RulePlan> {
    let m = integer_exponent(input, "m")?;
    if m < 1 {
        return None;
    }
    let (a, b) = linear_parts(input)?;
    let x = input.x();
    let u = Expr::add([a.clone(), Expr::mul([b.clone(), x.clone()])]);
    let exponential = unary("exp", u);
    let primitive = ratio(
        Expr::mul([pow(x.clone(), m), exponential.clone()]),
        b.clone(),
    )?;
    let weight = ratio(Expr::integer(-m), b.clone())?;
    let child = if m == 1 {
        exponential
    } else {
        Expr::mul([pow(x, m - 1), exponential])
    };
    Some(RulePlan::new(primitive).with_integral(weight, child))
}

fn exp_trig_monomial_pattern(x: &Symbol, head: &str) -> Pattern {
    mul([
        power(variable(x), Pattern::opt_pow_exp("m")),
        call("exp", affine(x)),
        call(head, affine_named(x, "c", "d")),
    ])
}

fn exp_trig_monomial(input: &RuleInput<'_>, sine: bool) -> Option<RulePlan> {
    let m = integer_exponent(input, "m")?;
    if !(1..=16).contains(&m) {
        return None;
    }
    let (a, b) = linear_parts(input)?;
    let (c, d) = linear_parts_named(input, "c", "d")?;
    let x = input.x();
    let u = Expr::add([a.clone(), Expr::mul([b.clone(), x.clone()])]);
    let v = Expr::add([c.clone(), Expr::mul([d.clone(), x.clone()])]);
    let sin = unary("sin", v.clone());
    let cos = unary("cos", v);
    let (same, cross) = if sine { (sin, cos) } else { (cos, sin) };
    let denominator = Expr::add([pow(b.clone(), 2), pow(d.clone(), 2)]);
    let cross_coefficient = if sine { neg(d.clone()) } else { d.clone() };
    let harmonic = Expr::add([
        Expr::mul([b.clone(), same.clone()]),
        Expr::mul([cross_coefficient.clone(), cross.clone()]),
    ]);
    let explicit = ratio(
        Expr::mul([pow(x.clone(), m), unary("exp", u.clone()), harmonic]),
        denominator.clone(),
    )?;
    let weight = ratio(Expr::integer(-m), denominator)?;
    let lower = |trig: Expr| {
        if m == 1 {
            Expr::mul([unary("exp", u.clone()), trig])
        } else {
            Expr::mul([pow(x.clone(), m - 1), unary("exp", u.clone()), trig])
        }
    };
    Some(
        RulePlan::new(explicit)
            .with_integral(Expr::mul([weight.clone(), b.clone()]), lower(same))
            .with_integral(Expr::mul([weight, cross_coefficient]), lower(cross)),
    )
}

fn x_times_exp_quadratic_pattern(x: &Symbol) -> Pattern {
    mul([
        add([
            mul([power(variable(x), literal(2)), capture("c")]),
            Pattern::opt_add_term("d"),
        ]),
        call(
            "exp",
            add([
                mul([power(variable(x), literal(2)), capture("b")]),
                Pattern::opt_add_term("a"),
            ]),
        ),
    ])
}

fn x_times_exp_quadratic(input: &RuleInput<'_>) -> Option<RulePlan> {
    let a = input.binding("a");
    let b = input.binding("b");
    let c = input.binding("c");
    let d = input.binding("d");
    if !input.is_constant(a)
        || !input.is_constant(b)
        || !input.is_constant(c)
        || !input.is_constant(d)
    {
        return None;
    }
    if d != &Expr::integer(1) || c != &Expr::mul([Expr::integer(2), b.clone()]) {
        return None;
    }
    let x = input.x();
    let exponent = Expr::add([a.clone(), Expr::mul([b.clone(), pow(x.clone(), 2)])]);
    Some(RulePlan::new(Expr::mul([x, unary("exp", exponent)])))
}

fn exp_affine(input: &RuleInput<'_>) -> Option<RulePlan> {
    let (_, b) = linear_parts(input)?;
    Some(RulePlan::new(ratio(input.expression().clone(), b.clone())?))
}

fn log_over_x_pattern(x: &Symbol) -> Pattern {
    mul([
        power(variable(x), literal(-1)),
        power(call("log", variable(x)), Pattern::opt_pow_exp("n")),
    ])
}

fn log_reciprocal_pattern(x: &Symbol) -> Pattern {
    power(
        mul([
            variable(x),
            power(call("log", variable(x)), Pattern::opt_pow_exp("n")),
        ]),
        literal(-1),
    )
}

fn log_over_x(input: &RuleInput<'_>) -> Option<RulePlan> {
    integrate_log_over_x(input, integer_exponent(input, "n")?)
}

fn log_reciprocal(input: &RuleInput<'_>) -> Option<RulePlan> {
    integrate_log_over_x(input, integer_exponent(input, "n")?.checked_neg()?)
}

fn integrate_log_over_x(input: &RuleInput<'_>, n: i64) -> Option<RulePlan> {
    let log_x = unary("log", input.x());
    let result = if n == -1 {
        Expr::log_abs(log_x)
    } else {
        let p = n.checked_add(1)?;
        Expr::mul([q(1, p), pow(log_x, p)])
    };
    Some(RulePlan::new(result))
}

fn log_power_pattern(x: &Symbol) -> Pattern {
    power(call("log", affine(x)), Pattern::opt_pow_exp("n"))
}

fn log_monomial_pattern(x: &Symbol) -> Pattern {
    mul([
        power(variable(x), Pattern::opt_pow_exp("m")),
        log_power_pattern(x),
    ])
}

fn log_monomial(input: &RuleInput<'_>) -> Option<RulePlan> {
    let m = integer_exponent(input, "m")?;
    (m > 0).then(|| reduce_log_power(input, m)).flatten()
}

fn log_power(input: &RuleInput<'_>) -> Option<RulePlan> {
    reduce_log_power(input, 0)
}

fn reduce_log_power(input: &RuleInput<'_>, m: i64) -> Option<RulePlan> {
    let n = integer_exponent(input, "n")?;
    if n < 1 {
        return None;
    }
    let (a, b) = linear_parts(input)?;
    let x = input.x();
    let u = Expr::add([a.clone(), Expr::mul([b.clone(), x.clone()])]);
    let logarithm = unary("log", u.clone());
    let m_next = m.checked_add(1)?;
    let inverse_slope = ratio(q(1, m_next), b.clone())?;
    let base = Expr::mul([inverse_slope.clone(), u, log_product(&x, &logarithm, m, n)]);
    // Differentiating x^m u log(u)^n lowers either the polynomial degree or the log power.
    let mut plan =
        RulePlan::new(base).with_integral(q(-n, m_next), log_product(&x, &logarithm, m, n - 1));
    if m > 0 && !a.as_rational().is_some_and(Zero::is_zero) {
        plan = plan.with_integral(
            Expr::mul([Expr::integer(-m), a.clone(), inverse_slope]),
            log_product(&x, &logarithm, m - 1, n),
        );
    }
    Some(plan)
}

fn log_product(x: &Expr, logarithm: &Expr, m: i64, n: i64) -> Expr {
    Expr::mul(
        [(m, x), (n, logarithm)]
            .into_iter()
            .filter(|(degree, _)| *degree != 0)
            .map(|(degree, base)| pow(base.clone(), degree)),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{IntegrateOptions, IntegrateOutcome, VerificationMode, integrate};

    #[test]
    fn shifted_monomial_log_power_reduces_both_exponents() {
        let x = Expr::symbol("t");
        let log = unary("log", Expr::add([Expr::integer(2), x.clone()]));
        let integrand = Expr::mul([pow(x, 2), pow(log, 2)]);
        let options = IntegrateOptions::default().with_verification(VerificationMode::Both);
        let result = integrate(&integrand, &Symbol::new("t"), &options).unwrap();
        assert!(
            matches!(result.outcome(), IntegrateOutcome::Solved(_)),
            "{result:?}"
        );
        assert!(result.verification().unwrap().is_verified(), "{result:?}");
    }

    #[test]
    fn grouped_and_split_reciprocal_logarithms_have_the_same_primitive() {
        let x = Expr::symbol("t");
        let logarithm = unary("log", x.clone());
        let grouped = pow(Expr::mul([x.clone(), logarithm.clone()]), -1);
        let split = Expr::mul([pow(x, -1), pow(logarithm.clone(), -1)]);
        let expected = unary("log_abs", logarithm);
        let options = IntegrateOptions::default().with_verification(VerificationMode::Both);
        for integrand in [grouped, split] {
            let result = integrate(&integrand, &Symbol::new("t"), &options).unwrap();
            assert_eq!(
                result.outcome(),
                &IntegrateOutcome::Solved(expected.clone())
            );
            assert!(result.verification().unwrap().is_verified(), "{result:?}");
        }
    }
}
