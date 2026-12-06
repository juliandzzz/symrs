use num_rational::BigRational;
use num_traits::{Signed, Zero};
use symrs_core::{Expr, Symbol, pattern::Pattern};

use super::scalar::integer_exponent;
use super::shape::{
    add, affine, affine_named, call, linear_parts, linear_parts_named, literal, mul, neg, pow,
    power, q, ratio, unary, variable,
};
use crate::{RuleInput, RulePlan};
use Hyperbolic::{Cosh, Coth, Csch, Sech, Sinh, Tanh};

const MAX_POWER: i64 = 64;

pub(super) const RULES: &[crate::CompiledRule] = &[
    crate::integ_rule!(
        "sinh-cosh-product-powers-affine",
        660,
        |x| paired_power_pattern(x, Sinh, Cosh),
        sinh_cosh_product
    ),
    crate::integ_rule!(
        "tanh-sech-powers-affine",
        660,
        |x| paired_power_pattern(x, Tanh, Sech),
        |input| paired_power_reduction(input, Tanh, Sech)
    ),
    crate::integ_rule!(
        "coth-csch-powers-affine",
        660,
        |x| paired_power_pattern(x, Coth, Csch),
        |input| paired_power_reduction(input, Coth, Csch)
    ),
    crate::integ_rule!(
        "monomial-times-sinh-affine",
        650,
        |x| monomial_pattern(x, Sinh),
        |input| monomial_hyperbolic(input, Cosh)
    ),
    crate::integ_rule!(
        "monomial-times-cosh-affine",
        650,
        |x| monomial_pattern(x, Cosh),
        |input| monomial_hyperbolic(input, Sinh)
    ),
    crate::integ_rule!(
        "reciprocal-affine-cosh",
        620,
        |x| reciprocal_denominator_pattern(x, Cosh, -1),
        reciprocal_cosh
    ),
    crate::integ_rule!(
        "reciprocal-affine-sinh",
        620,
        |x| reciprocal_denominator_pattern(x, Sinh, -1),
        reciprocal_sinh
    ),
    crate::integ_rule!(
        "reciprocal-sinh-cosh-affine",
        620,
        |x| power(
            mul([call("sinh", affine(x)), call("cosh", affine(x))]),
            literal(-1)
        ),
        reciprocal_sinh_cosh
    ),
    crate::integ_rule!(
        "reciprocal-affine-cosh-squared",
        610,
        |x| reciprocal_denominator_pattern(x, Cosh, -2),
        reciprocal_cosh_squared
    ),
    crate::integ_rule!(
        "reciprocal-affine-sinh-squared",
        610,
        |x| reciprocal_denominator_pattern(x, Sinh, -2),
        reciprocal_sinh_squared
    ),
    crate::integ_rule!(
        "sinh-power-affine",
        510,
        |x| Sinh.power_pattern(x),
        sinh_power
    ),
    crate::integ_rule!(
        "cosh-power-affine",
        510,
        |x| Cosh.power_pattern(x),
        cosh_power
    ),
    crate::integ_rule!(
        "tanh-power-affine",
        510,
        |x| Tanh.power_pattern(x),
        tanh_power
    ),
    crate::integ_rule!(
        "coth-power-affine",
        510,
        |x| Coth.power_pattern(x),
        coth_power
    ),
    crate::integ_rule!(
        "sech-power-affine",
        510,
        |x| Sech.power_pattern(x),
        sech_power
    ),
    crate::integ_rule!(
        "csch-power-affine",
        510,
        |x| Csch.power_pattern(x),
        csch_power
    ),
    crate::integ_rule!("sinh-affine", 470, |x| call("sinh", affine(x)), |input| {
        affine_primitive(input, "cosh")
    }),
    crate::integ_rule!("cosh-affine", 470, |x| call("cosh", affine(x)), |input| {
        affine_primitive(input, "sinh")
    }),
    crate::integ_rule!("tanh-affine", 470, |x| call("tanh", affine(x)), tanh_affine),
    crate::integ_rule!(
        "sech-squared-affine",
        500,
        |x| power(call("sech", affine(x)), literal(2)),
        sech_squared_affine
    ),
    crate::integ_rule!(
        "reciprocal-cosh-squared-affine",
        500,
        |x| power(call("cosh", affine(x)), literal(-2)),
        sech_squared_affine
    ),
];

#[derive(Clone, Copy)]
enum Hyperbolic {
    Sinh,
    Cosh,
    Tanh,
    Coth,
    Sech,
    Csch,
}

impl Hyperbolic {
    fn name(self) -> &'static str {
        match self {
            Sinh => "sinh",
            Cosh => "cosh",
            Tanh => "tanh",
            Coth => "coth",
            Sech => "sech",
            Csch => "csch",
        }
    }

    fn at(self, argument: Expr) -> Expr {
        unary(self.name(), argument)
    }

    fn power_pattern(self, x: &Symbol) -> Pattern {
        power(call(self.name(), affine(x)), Pattern::opt_pow_exp("n"))
    }
}

fn paired_power_pattern(x: &Symbol, first: Hyperbolic, second: Hyperbolic) -> Pattern {
    mul([
        power(call(first.name(), affine(x)), Pattern::opt_pow_exp("m")),
        power(call(second.name(), affine(x)), Pattern::opt_pow_exp("n")),
    ])
}

fn monomial_pattern(x: &Symbol, head: Hyperbolic) -> Pattern {
    mul([
        power(variable(x), Pattern::opt_pow_exp("m")),
        call(head.name(), affine(x)),
    ])
}

fn reciprocal_denominator_pattern(x: &Symbol, head: Hyperbolic, exponent: i64) -> Pattern {
    power(
        add([
            mul([
                Pattern::opt_mul_factor("b"),
                call(head.name(), affine_named(x, "c", "d")),
            ]),
            Pattern::opt_add_term("a"),
        ]),
        literal(exponent),
    )
}

fn sinh_cosh_product(input: &RuleInput<'_>) -> Option<RulePlan> {
    let m = integer_exponent(input, "m")?;
    let n = integer_exponent(input, "n")?;
    let (_, b) = linear_parts(input)?;
    let u = affine_argument(input)?;
    if m == 1 && (-MAX_POWER..=MAX_POWER).contains(&n) {
        let cosh = Cosh.at(u);
        let (primitive, denominator) = if n == -1 {
            (unary("log", cosh), b.clone())
        } else {
            (
                power_or_one(&cosh, n + 1),
                Expr::mul([b.clone(), Expr::integer(n + 1)]),
            )
        };
        return Some(RulePlan::new(ratio(primitive, denominator)?));
    }
    if m == -1 && n == -1 {
        let tangent = unary("tanh", u);
        return Some(RulePlan::new(ratio(Expr::log_abs(tangent), b.clone())?));
    }
    if !(1..=MAX_POWER).contains(&m) || !(1..=MAX_POWER).contains(&n) {
        return None;
    }
    let sinh = Sinh.at(u.clone());
    let cosh = Cosh.at(u);
    let primitive = ratio(
        Expr::mul([power_or_one(&sinh, m + 1), power_or_one(&cosh, n - 1)]),
        Expr::mul([Expr::integer(m + 1), b.clone()]),
    )?;
    let plan = RulePlan::new(primitive);
    if n == 1 {
        Some(plan)
    } else {
        let child = Expr::mul([power_or_one(&sinh, m + 2), power_or_one(&cosh, n - 2)]);
        Some(plan.with_integral(q(1 - n, m + 1), child))
    }
}

fn paired_power_reduction(
    input: &RuleInput<'_>,
    tangent: Hyperbolic,
    secant: Hyperbolic,
) -> Option<RulePlan> {
    let m = integer_exponent(input, "m")?;
    let n = integer_exponent(input, "n")?;
    if !(1..=MAX_POWER).contains(&m) || n.unsigned_abs() > MAX_POWER as u64 {
        return None;
    }
    let (_, b) = linear_parts(input)?;
    let u = affine_argument(input)?;
    if m == 2 && n == -1 {
        let primitive = if matches!((tangent, secant), (Tanh, Sech)) {
            Expr::add([Sinh.at(u.clone()), neg(unary("ArcTan", Sinh.at(u)))])
        } else {
            Expr::add([
                Cosh.at(u.clone()),
                Expr::log_abs(unary("tanh", Expr::mul([q(1, 2), u]))),
            ])
        };
        return Some(RulePlan::new(ratio(primitive, b.clone())?));
    }
    let denominator = m.checked_add(n)?.checked_sub(1)?;
    if denominator == 0 {
        return None;
    }
    let tangent = tangent.at(u.clone());
    let secant = secant.at(u);
    let primitive = ratio(
        neg(Expr::mul([
            power_or_one(&tangent, m - 1),
            power_or_one(&secant, n),
        ])),
        Expr::mul([Expr::integer(denominator), b.clone()]),
    )?;
    let plan = RulePlan::new(primitive);
    if m == 1 {
        Some(plan)
    } else {
        let child = Expr::mul([power_or_one(&tangent, m - 2), power_or_one(&secant, n)]);
        Some(plan.with_integral(q(m - 1, denominator), child))
    }
}

fn monomial_hyperbolic(input: &RuleInput<'_>, opposite: Hyperbolic) -> Option<RulePlan> {
    let m = integer_exponent(input, "m")?;
    if !(1..=MAX_POWER).contains(&m) {
        return None;
    }
    let (_, b) = linear_parts(input)?;
    let u = affine_argument(input)?;
    let x = input.x();
    let other = opposite.at(u);
    let primitive = ratio(Expr::mul([power_or_one(&x, m), other.clone()]), b.clone())?;
    let child = Expr::mul([power_or_one(&x, m - 1), other]);
    Some(RulePlan::new(primitive).with_integral(ratio(Expr::integer(-m), b.clone())?, child))
}

fn sinh_power(input: &RuleInput<'_>) -> Option<RulePlan> {
    let n = integer_exponent(input, "n")?;
    if n == 1 {
        return None;
    }
    let (_, b) = linear_parts(input)?;
    let u = affine_argument(input)?;
    if n < 0 {
        if n < -MAX_POWER {
            return None;
        }
        return Some(RulePlan::integral(power_or_one(&Csch.at(u), -n)));
    }
    if !(2..=MAX_POWER).contains(&n) {
        return None;
    }
    let sinh = Sinh.at(u.clone());
    let cosh = Cosh.at(u);
    let primitive = ratio(
        Expr::mul([power_or_one(&sinh, n - 1), cosh]),
        Expr::mul([Expr::integer(n), b.clone()]),
    )?;
    Some(RulePlan::new(primitive).with_integral(q(1 - n, n), power_or_one(&sinh, n - 2)))
}

fn cosh_power(input: &RuleInput<'_>) -> Option<RulePlan> {
    let n = integer_exponent(input, "n")?;
    if n == 1 {
        return None;
    }
    let (_, b) = linear_parts(input)?;
    let u = affine_argument(input)?;
    if n < 0 {
        if n < -MAX_POWER {
            return None;
        }
        return Some(RulePlan::integral(power_or_one(&Sech.at(u), -n)));
    }
    if !(2..=MAX_POWER).contains(&n) {
        return None;
    }
    let sinh = Sinh.at(u.clone());
    let cosh = Cosh.at(u);
    let primitive = ratio(
        Expr::mul([power_or_one(&cosh, n - 1), sinh]),
        Expr::mul([Expr::integer(n), b.clone()]),
    )?;
    Some(RulePlan::new(primitive).with_integral(q(n - 1, n), power_or_one(&cosh, n - 2)))
}

fn tanh_power(input: &RuleInput<'_>) -> Option<RulePlan> {
    let n = integer_exponent(input, "n")?;
    if n == 1 {
        return None;
    }
    let (_, b) = linear_parts(input)?;
    let u = affine_argument(input)?;
    if n < 0 {
        if n < -MAX_POWER {
            return None;
        }
        return Some(RulePlan::integral(power_or_one(&Coth.at(u), -n)));
    }
    if !(2..=MAX_POWER).contains(&n) {
        return None;
    }
    let tangent = Tanh.at(u);
    let primitive = ratio(
        neg(power_or_one(&tangent, n - 1)),
        Expr::mul([Expr::integer(n - 1), b.clone()]),
    )?;
    Some(RulePlan::new(primitive).with_integral(Expr::integer(1), power_or_one(&tangent, n - 2)))
}

fn coth_power(input: &RuleInput<'_>) -> Option<RulePlan> {
    let n = integer_exponent(input, "n")?;
    let (_, b) = linear_parts(input)?;
    let u = affine_argument(input)?;
    if n < 0 {
        if n < -MAX_POWER {
            return None;
        }
        return Some(RulePlan::integral(power_or_one(&Tanh.at(u), -n)));
    }
    if n == 1 {
        return Some(RulePlan::new(ratio(Expr::log_abs(Sinh.at(u)), b.clone())?));
    }
    if !(2..=MAX_POWER).contains(&n) {
        return None;
    }
    let cotangent = Coth.at(u);
    let primitive = ratio(
        neg(power_or_one(&cotangent, n - 1)),
        Expr::mul([Expr::integer(n - 1), b.clone()]),
    )?;
    Some(RulePlan::new(primitive).with_integral(Expr::integer(1), power_or_one(&cotangent, n - 2)))
}

fn sech_power(input: &RuleInput<'_>) -> Option<RulePlan> {
    let n = integer_exponent(input, "n")?;
    let (_, b) = linear_parts(input)?;
    let u = affine_argument(input)?;
    if n < 0 {
        if n < -MAX_POWER {
            return None;
        }
        return Some(RulePlan::integral(power_or_one(&Cosh.at(u), -n)));
    }
    if n == 1 {
        let primitive = ratio(unary("ArcTan", Sinh.at(u)), b.clone())?;
        return Some(RulePlan::new(primitive));
    }
    if n == 2 {
        return None;
    }
    if n > MAX_POWER {
        return None;
    }
    let secant = Sech.at(u.clone());
    let tangent = Tanh.at(u);
    let primitive = ratio(
        Expr::mul([power_or_one(&secant, n - 2), tangent]),
        Expr::mul([Expr::integer(n - 1), b.clone()]),
    )?;
    Some(RulePlan::new(primitive).with_integral(q(n - 2, n - 1), power_or_one(&secant, n - 2)))
}

fn csch_power(input: &RuleInput<'_>) -> Option<RulePlan> {
    let n = integer_exponent(input, "n")?;
    let (_, b) = linear_parts(input)?;
    let u = affine_argument(input)?;
    if n < 0 {
        if n < -MAX_POWER {
            return None;
        }
        return Some(RulePlan::integral(power_or_one(&Sinh.at(u), -n)));
    }
    if n == 1 {
        let half = Expr::mul([q(1, 2), u]);
        let primitive = ratio(Expr::log_abs(unary("tanh", half)), b.clone())?;
        return Some(RulePlan::new(primitive));
    }
    if n > MAX_POWER {
        return None;
    }
    let cosecant = Csch.at(u.clone());
    let cotangent = Coth.at(u);
    let primitive = ratio(
        neg(Expr::mul([power_or_one(&cosecant, n - 2), cotangent])),
        Expr::mul([Expr::integer(n - 1), b.clone()]),
    )?;
    Some(RulePlan::new(primitive).with_integral(q(2 - n, n - 1), power_or_one(&cosecant, n - 2)))
}

fn reciprocal_cosh(input: &RuleInput<'_>) -> Option<RulePlan> {
    let (a, b) = nonzero_rational_pair(input)?;
    let (_, slope) = linear_parts_named(input, "c", "d")?;
    let u = affine_argument_named(input, "c", "d")?;
    let half_angle = unary("tanh", Expr::mul([q(1, 2), u]));
    let plus = &a + &b;
    let minus = &a - &b;
    let discriminant = &plus * &minus;
    // The t = tanh(u/2) integrand is 2 / (plus - minus*t^2).
    let primitive = if plus.is_zero() {
        ratio(
            Expr::integer(2),
            Expr::mul([rational_expr(&minus), half_angle, slope.clone()]),
        )?
    } else if minus.is_zero() {
        ratio(
            Expr::mul([Expr::integer(2), half_angle]),
            Expr::mul([rational_expr(&plus), slope.clone()]),
        )?
    } else {
        let root = rational_sqrt(&discriminant.abs())?;
        let kernel = rational_sqrt(&(&minus / &plus).abs())?;
        let z = Expr::mul([kernel, half_angle]);
        let value = if discriminant.is_positive() {
            let numerator = Expr::add([Expr::integer(1), z.clone()]);
            let denominator = Expr::add([Expr::integer(1), neg(z)]);
            Expr::log_abs(ratio(numerator, denominator)?)
        } else {
            Expr::mul([Expr::integer(2), unary("ArcTan", z)])
        };
        ratio(
            Expr::mul([rational_expr(&plus.signum()), value]),
            Expr::mul([root, slope.clone()]),
        )?
    };
    Some(RulePlan::new(primitive))
}

fn reciprocal_sinh(input: &RuleInput<'_>) -> Option<RulePlan> {
    let (a, b) = nonzero_rational_pair(input)?;
    let (_, slope) = linear_parts_named(input, "c", "d")?;
    let slope = slope.clone();
    let u = affine_argument_named(input, "c", "d")?;
    let half_angle = unary("tanh", Expr::mul([q(1, 2), u]));
    let root = rational_sqrt(&(&a * &a + &b * &b))?;
    let shifted = Expr::mul([rational_expr(&a), half_angle]);
    let numerator = Expr::add([shifted.clone(), neg(rational_expr(&b)), root.clone()]);
    let denominator = Expr::add([shifted, neg(rational_expr(&b)), neg(root.clone())]);
    let transformed = ratio(numerator, denominator)?;
    Some(RulePlan::new(ratio(
        Expr::log_abs(transformed),
        Expr::mul([root, slope]),
    )?))
}

fn reciprocal_cosh_squared(input: &RuleInput<'_>) -> Option<RulePlan> {
    let (a, b) = nonzero_rational_pair(input)?;
    if a == b || a == -b.clone() {
        return None;
    }
    let (_, slope) = linear_parts_named(input, "c", "d")?;
    let slope = slope.clone();
    let u = affine_argument_named(input, "c", "d")?;
    let cosh = Cosh.at(u.clone());
    let sinh = Sinh.at(u);
    let denominator = Expr::add([rational_expr(&a), Expr::mul([rational_expr(&b), cosh])]);
    let discriminant = &a * &a - &b * &b;
    let primitive = ratio(
        neg(Expr::mul([rational_expr(&b), sinh])),
        Expr::mul([rational_expr(&discriminant), slope, denominator.clone()]),
    )?;
    Some(
        RulePlan::new(primitive)
            .with_integral(rational_expr(&(&a / &discriminant)), pow(denominator, -1)),
    )
}

fn reciprocal_sinh_squared(input: &RuleInput<'_>) -> Option<RulePlan> {
    let (a, b) = nonzero_rational_pair(input)?;
    let (_, slope) = linear_parts_named(input, "c", "d")?;
    let slope = slope.clone();
    let u = affine_argument_named(input, "c", "d")?;
    let cosh = Cosh.at(u.clone());
    let sinh = Sinh.at(u);
    let denominator = Expr::add([rational_expr(&a), Expr::mul([rational_expr(&b), sinh])]);
    let discriminant = &a * &a + &b * &b;
    let primitive = ratio(
        neg(Expr::mul([rational_expr(&b), cosh])),
        Expr::mul([rational_expr(&discriminant), slope, denominator.clone()]),
    )?;
    Some(
        RulePlan::new(primitive)
            .with_integral(rational_expr(&(&a / &discriminant)), pow(denominator, -1)),
    )
}

fn reciprocal_sinh_cosh(input: &RuleInput<'_>) -> Option<RulePlan> {
    let (_, b) = linear_parts(input)?;
    let u = affine_argument(input)?;
    Some(RulePlan::new(ratio(
        Expr::log_abs(unary("tanh", u)),
        b.clone(),
    )?))
}

fn affine_primitive(input: &RuleInput<'_>, primitive: &str) -> Option<RulePlan> {
    let (_, b) = linear_parts(input)?;
    let u = &input.expression().children()[0];
    Some(RulePlan::new(ratio(
        unary(primitive, u.clone()),
        b.clone(),
    )?))
}

fn tanh_affine(input: &RuleInput<'_>) -> Option<RulePlan> {
    let (_, b) = linear_parts(input)?;
    let u = &input.expression().children()[0];
    Some(RulePlan::new(ratio(
        unary("log", unary("cosh", u.clone())),
        b.clone(),
    )?))
}

fn sech_squared_affine(input: &RuleInput<'_>) -> Option<RulePlan> {
    let (a, b) = linear_parts(input)?;
    let u = Expr::add([a.clone(), Expr::mul([b.clone(), input.x()])]);
    Some(RulePlan::new(ratio(unary("tanh", u), b.clone())?))
}

fn affine_argument(input: &RuleInput<'_>) -> Option<Expr> {
    let (a, b) = linear_parts(input)?;
    Some(Expr::add([a.clone(), Expr::mul([b.clone(), input.x()])]))
}

fn affine_argument_named(input: &RuleInput<'_>, offset: &str, slope: &str) -> Option<Expr> {
    let (a, b) = linear_parts_named(input, offset, slope)?;
    Some(Expr::add([a.clone(), Expr::mul([b.clone(), input.x()])]))
}

fn power_or_one(base: &Expr, exponent: i64) -> Expr {
    if exponent == 0 {
        Expr::integer(1)
    } else {
        pow(base.clone(), exponent)
    }
}

fn nonzero_rational_pair(input: &RuleInput<'_>) -> Option<(BigRational, BigRational)> {
    let a = input.binding("a").as_rational()?.clone();
    let b = input.binding("b").as_rational()?.clone();
    (!a.is_zero() && !b.is_zero()).then_some((a, b))
}

fn rational_expr(value: &BigRational) -> Expr {
    Expr::from_normalized_rational(value.clone())
}

fn rational_sqrt(value: &BigRational) -> Option<Expr> {
    Expr::pow_rational(rational_expr(value), BigRational::new(1.into(), 2.into())).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{IntegrateOptions, IntegrateOutcome, VerificationMode, integrate};
    use symrs_core::Symbol;

    fn assert_verified(integrand: &Expr) {
        let options = IntegrateOptions::default().with_verification(VerificationMode::Both);
        let result = integrate(integrand, &Symbol::new("t"), &options).unwrap();
        assert!(
            matches!(result.outcome(), IntegrateOutcome::Solved(_)),
            "{integrand} -> {result:?}"
        );
        assert!(
            result.verification().unwrap().is_verified(),
            "{integrand} -> {result:?}"
        );
    }

    #[test]
    fn reciprocal_cosh_squared_uses_the_sech_squared_primitive() {
        let u = Expr::add([Expr::integer(2), Expr::symbol("t")]);
        let expected = IntegrateOutcome::Solved(unary("tanh", u.clone()));
        for (head, exponent) in [("cosh", -2), ("sech", 2)] {
            let integrand = Expr::pow(unary(head, u.clone()), exponent).unwrap();
            let result =
                integrate(&integrand, &Symbol::new("t"), &IntegrateOptions::default()).unwrap();
            assert_eq!(result.outcome(), &expected);
        }
    }

    #[test]
    fn hyperbolic_power_reductions_verify() {
        for exponent in 2..=5 {
            let argument = Expr::add([
                Expr::integer(1),
                Expr::mul([Expr::integer(2), Expr::symbol("t")]),
            ]);
            for head in ["sinh", "cosh", "tanh", "coth", "sech", "csch"] {
                assert_verified(&Expr::pow(unary(head, argument.clone()), exponent).unwrap());
            }
        }
    }

    #[test]
    fn hyperbolic_products_and_reciprocals_verify() {
        let t = Expr::symbol("t");
        let sinh = unary("sinh", t.clone());
        let cosh = unary("cosh", t.clone());
        let tanh = unary("tanh", t.clone());
        let sech = unary("sech", t.clone());
        let coth = unary("coth", t.clone());
        let csch = unary("csch", t.clone());
        let cases = [
            Expr::mul([
                Expr::pow(sinh.clone(), 3).unwrap(),
                Expr::pow(cosh, 2).unwrap(),
            ]),
            Expr::mul([
                Expr::pow(tanh.clone(), 3).unwrap(),
                Expr::pow(sech, 2).unwrap(),
            ]),
            Expr::mul([
                Expr::pow(coth.clone(), 3).unwrap(),
                Expr::pow(csch, 2).unwrap(),
            ]),
            Expr::mul([Expr::pow(Expr::symbol("t"), 2).unwrap(), sinh]),
            Expr::pow(
                Expr::add([Expr::integer(2), unary("cosh", Expr::symbol("t"))]),
                -1,
            )
            .unwrap(),
            Expr::pow(
                Expr::add([
                    Expr::integer(1),
                    Expr::mul([Expr::integer(2), unary("cosh", Expr::symbol("t"))]),
                ]),
                -2,
            )
            .unwrap(),
            Expr::pow(
                Expr::add([Expr::integer(2), unary("sinh", Expr::symbol("t"))]),
                -1,
            )
            .unwrap(),
            Expr::pow(
                Expr::mul([
                    unary("sinh", Expr::symbol("t")),
                    unary("cosh", Expr::symbol("t")),
                ]),
                -1,
            )
            .unwrap(),
        ];
        for integrand in cases {
            assert_verified(&integrand);
        }
    }
}
