use num_rational::BigRational;
use symrs_core::{
    Expr, Symbol,
    pattern::{ExprHead, Pattern},
};

use super::scalar::integer_exponent;
use super::shape::{call, pow, power, q, ratio, unary};
use crate::{RuleInput, RulePlan};

mod affine_rules;
mod half_angle;
mod powers;

use Circular::{Cos, Cot, Csc, Sec, Sin, Tan};

pub(super) const RULES: &[crate::CompiledRule] = &[
    // Rational trigonometric forms: Weierstrass and tangent substitutions.
    crate::integ_rule!(
        "half-angle-sine-linear",
        720,
        half_angle::sine_linear_pattern,
        half_angle::sine_linear
    ),
    crate::integ_rule!(
        "half-angle-cosine-linear",
        720,
        half_angle::cosine_linear_pattern,
        half_angle::cosine_linear
    ),
    crate::integ_rule!(
        "half-angle-sine-cosine-arctan",
        715,
        half_angle::sine_cosine_pattern,
        half_angle::sine_cosine_arctan
    ),
    crate::integ_rule!(
        "half-angle-sine-cosine-log",
        715,
        half_angle::sine_cosine_pattern,
        half_angle::sine_cosine_log
    ),
    crate::integ_rule!(
        "half-angle-sine-cosine-double-root",
        715,
        half_angle::sine_cosine_pattern,
        half_angle::sine_cosine_double_root
    ),
    crate::integ_rule!(
        "half-angle-sin2-cos2",
        715,
        half_angle::sin2_cos2_pattern,
        half_angle::sin2_cos2
    ),
    crate::integ_rule!(
        "half-angle-sin2-offset",
        710,
        half_angle::sin2_offset_pattern,
        half_angle::sin2_offset
    ),
    crate::integ_rule!(
        "half-angle-cos2-offset",
        710,
        half_angle::cos2_offset_pattern,
        half_angle::cos2_offset
    ),
    // Signed power products route to the substitution family that terminates.
    crate::integ_rule!(
        "sin-cos-tan-sec-bridge",
        650,
        powers::sine_cosine_powers,
        powers::sin_cos_to_tan_sec
    ),
    crate::integ_rule!(
        "sin-cos-cot-csc-bridge",
        650,
        powers::sine_cosine_powers,
        powers::sin_cos_to_cot_csc
    ),
    crate::integ_rule!(
        "sin-cos-sec-csc-bridge",
        650,
        powers::sine_cosine_powers,
        powers::sin_cos_to_sec_csc
    ),
    crate::integ_rule!(
        "tan-sec-signed-power",
        650,
        |x| powers::tangent_secant_powers(x, Tan, Sec),
        |input| powers::signed_tangent_secant(input, Tan, Sec)
    ),
    crate::integ_rule!(
        "tan-sec-unit-index",
        645,
        |x| powers::tangent_secant_powers(x, Tan, Sec),
        |input| powers::unit_index_tangent_secant(input, Tan, Sec)
    ),
    crate::integ_rule!(
        "tan-sec-sign-bridge",
        640,
        |x| powers::tangent_secant_powers(x, Tan, Sec),
        powers::tangent_secant_sign_bridge
    ),
    crate::integ_rule!(
        "cot-csc-signed-power",
        650,
        |x| powers::tangent_secant_powers(x, Cot, Csc),
        |input| powers::signed_tangent_secant(input, Cot, Csc)
    ),
    crate::integ_rule!(
        "cot-csc-unit-index",
        645,
        |x| powers::tangent_secant_powers(x, Cot, Csc),
        |input| powers::unit_index_tangent_secant(input, Cot, Csc)
    ),
    crate::integ_rule!(
        "cot-csc-sign-bridge",
        640,
        |x| powers::tangent_secant_powers(x, Cot, Csc),
        powers::cotangent_cosecant_sign_bridge
    ),
    crate::integ_rule!(
        "sec-csc-same-affine-powers",
        655,
        powers::secant_cosecant_powers,
        powers::secant_cosecant
    ),
    crate::integ_rule!(
        "sec-csc-sign-bridge",
        640,
        powers::secant_cosecant_powers,
        powers::secant_cosecant_sign_bridge
    ),
    // Polynomial times a single circular function.
    crate::integ_rule!(
        "monomial-times-sin-affine",
        640,
        |x| affine_rules::monomial_trig_pattern(x, "sin"),
        |input| affine_rules::monomial_trig(input, true)
    ),
    crate::integ_rule!(
        "monomial-times-cos-affine",
        640,
        |x| affine_rules::monomial_trig_pattern(x, "cos"),
        |input| affine_rules::monomial_trig(input, false)
    ),
    // Existing positive-power and affine rules.
    crate::integ_rule!(
        "sin-cos-same-affine-powers",
        660,
        |x| powers::same_argument_powers(x, Sin, Cos),
        powers::sine_cosine
    ),
    crate::integ_rule!(
        "tan-sec-same-affine-powers",
        660,
        |x| powers::same_argument_powers(x, Tan, Sec),
        |input| powers::tangent_secant(input, Tan, Sec)
    ),
    crate::integ_rule!(
        "cot-csc-same-affine-powers",
        660,
        |x| powers::same_argument_powers(x, Cot, Csc),
        |input| powers::tangent_secant(input, Cot, Csc)
    ),
    crate::integ_rule!(
        "sin-times-cos-affine",
        620,
        |x| affine_rules::two_arguments(x, Sin, Cos),
        |input| affine_rules::product_to_sum(input, Sin, Cos)
    ),
    crate::integ_rule!(
        "sin-times-sin-affine",
        620,
        |x| affine_rules::two_arguments(x, Sin, Sin),
        |input| affine_rules::product_to_sum(input, Sin, Sin)
    ),
    crate::integ_rule!(
        "cos-times-cos-affine",
        620,
        |x| affine_rules::two_arguments(x, Cos, Cos),
        |input| affine_rules::product_to_sum(input, Cos, Cos)
    ),
    crate::integ_rule!("sin-affine-power", 510, |x| Sin.power_pattern(x), |input| {
        Sin.integrate_power(input)
    }),
    crate::integ_rule!("cos-affine-power", 510, |x| Cos.power_pattern(x), |input| {
        Cos.integrate_power(input)
    }),
    crate::integ_rule!("tan-affine-power", 510, |x| Tan.power_pattern(x), |input| {
        Tan.integrate_power(input)
    }),
    crate::integ_rule!("cot-affine-power", 510, |x| Cot.power_pattern(x), |input| {
        Cot.integrate_power(input)
    }),
    crate::integ_rule!("sec-affine-power", 510, |x| Sec.power_pattern(x), |input| {
        Sec.integrate_power(input)
    }),
    crate::integ_rule!("csc-affine-power", 510, |x| Csc.power_pattern(x), |input| {
        Csc.integrate_power(input)
    }),
    crate::integ_rule!("sin-affine", 470, |x| Sin.affine_pattern(x), |input| Sin
        .integrate_affine(input)),
    crate::integ_rule!("cos-affine", 470, |x| Cos.affine_pattern(x), |input| Cos
        .integrate_affine(input)),
    crate::integ_rule!("tan-affine", 470, |x| Tan.affine_pattern(x), |input| Tan
        .integrate_affine(input)),
    crate::integ_rule!("cot-affine", 470, |x| Cot.affine_pattern(x), |input| Cot
        .integrate_affine(input)),
    crate::integ_rule!("sec-affine", 470, |x| Sec.affine_pattern(x), |input| Sec
        .integrate_affine(input)),
    crate::integ_rule!("csc-affine", 470, |x| Csc.affine_pattern(x), |input| Csc
        .integrate_affine(input)),
];

#[derive(Clone, Copy)]
pub(super) enum Circular {
    Sin,
    Cos,
    Tan,
    Cot,
    Sec,
    Csc,
}

impl Circular {
    pub(super) fn name(self) -> &'static str {
        match self {
            Sin => "sin",
            Cos => "cos",
            Tan => "tan",
            Cot => "cot",
            Sec => "sec",
            Csc => "csc",
        }
    }

    fn affine_pattern(self, x: &Symbol) -> Pattern {
        call(self.name(), super::shape::affine(x))
    }

    fn power_pattern(self, x: &Symbol) -> Pattern {
        power(
            self.affine_pattern(x),
            super::shape::typed("n", ExprHead::Integer),
        )
    }

    pub(super) fn at(self, argument: &Expr) -> Expr {
        unary(self.name(), argument.clone())
    }

    fn reciprocal(self) -> Self {
        match self {
            Sin => Csc,
            Cos => Sec,
            Tan => Cot,
            Cot => Tan,
            Sec => Cos,
            Csc => Sin,
        }
    }

    fn integrate_affine(self, input: &RuleInput<'_>) -> Option<RulePlan> {
        let (_, b) = super::shape::linear_parts(input)?;
        let u = &input.expression().children()[0];
        let primitive = match self {
            Sin => super::shape::neg(Cos.at(u)),
            Cos => Sin.at(u),
            Tan => super::shape::neg(Expr::log_abs(Cos.at(u))),
            Cot => Expr::log_abs(Sin.at(u)),
            Sec => Expr::log_abs(Expr::add([Sec.at(u), Tan.at(u)])),
            Csc => super::shape::neg(Expr::log_abs(Expr::add([Csc.at(u), Cot.at(u)]))),
        };
        Some(RulePlan::new(ratio(primitive, b.clone())?))
    }

    fn integrate_power(self, input: &RuleInput<'_>) -> Option<RulePlan> {
        let n = integer_exponent(input, "n")?;
        if (0..2).contains(&n) {
            return None;
        }
        let (a, b) = super::shape::linear_parts(input)?;
        let u = Expr::add([a.clone(), Expr::mul([b.clone(), input.x()])]);
        if n < 0 {
            return Some(RulePlan::integral(pow(
                self.reciprocal().at(&u),
                n.checked_neg()?,
            )));
        }

        let lower = n - 2;
        let f = self.at(&u);
        let (primitive, weight) = match self {
            Sin | Cos => {
                let other = if matches!(self, Sin) {
                    super::shape::neg(Cos.at(&u))
                } else {
                    Sin.at(&u)
                };
                (
                    Expr::mul([q(1, n), pow(f.clone(), n - 1), other]),
                    q(n - 1, n),
                )
            }
            Tan | Cot => {
                let sign = if matches!(self, Tan) { 1 } else { -1 };
                (
                    Expr::mul([q(sign, n - 1), pow(f.clone(), n - 1)]),
                    Expr::integer(-1),
                )
            }
            Sec | Csc => {
                let other = if matches!(self, Sec) {
                    Tan.at(&u)
                } else {
                    super::shape::neg(Cot.at(&u))
                };
                (
                    Expr::mul([q(1, n - 1), factor_power(&f, lower), other]),
                    q(lower, n - 1),
                )
            }
        };
        let plan = RulePlan::new(ratio(primitive, b.clone())?);
        if lower == 0 && matches!(self, Sec | Csc) {
            Some(plan)
        } else {
            Some(plan.with_integral(weight, factor_power(&f, lower)))
        }
    }
}

pub(super) fn factor_power(base: &Expr, degree: i64) -> Expr {
    if degree == 0 {
        Expr::integer(1)
    } else {
        pow(base.clone(), degree)
    }
}

pub(super) fn rational_binding(input: &RuleInput<'_>, binding: &str) -> Option<BigRational> {
    input.binding(binding).as_rational().cloned()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{IntegrateOptions, IntegrateOutcome, VerificationMode, integrate};

    #[test]
    fn product_to_sum_accepts_distinct_offsets_and_zero_difference_slope() {
        let bx = Expr::mul([Expr::integer(3), Expr::symbol("t")]);
        let u = Expr::add([Expr::integer(2), bx.clone()]);
        let v = Expr::add([Expr::integer(-1), bx]);
        let integrand = Expr::mul([Sin.at(&u), Cos.at(&v)]);
        let options = IntegrateOptions::default()
            .with_trace(true)
            .with_verification(VerificationMode::Both);
        let result = integrate(&integrand, &Symbol::new("t"), &options).unwrap();
        assert!(
            matches!(result.outcome(), IntegrateOutcome::Solved(_)),
            "{result:?}"
        );
        assert!(result.verification().unwrap().is_verified(), "{result:?}");
        assert_eq!(
            result.trace().unwrap().steps().next().unwrap().rule_id(),
            "sin-times-cos-affine"
        );
    }
    #[test]
    fn new_trig_families_are_solved_and_verified() {
        let x = Expr::symbol("x");
        let sin = Sin.at(&x);
        let cos = Cos.at(&x);
        let tan = Tan.at(&x);
        let cot = Cot.at(&x);
        let sec = Sec.at(&x);
        let csc = Csc.at(&x);
        let u = Expr::add([Expr::integer(1), Expr::mul([Expr::integer(2), x.clone()])]);
        let reciprocal = |denominator: Expr| pow(denominator, -1);
        let cases = vec![
            (
                "sine arctan",
                reciprocal(Expr::add([Expr::integer(2), sin.clone()])),
                "half-angle-sine-linear",
            ),
            (
                "sine log",
                reciprocal(Expr::add([
                    Expr::integer(1),
                    Expr::mul([Expr::integer(2), sin.clone()]),
                ])),
                "half-angle-sine-linear",
            ),
            (
                "sine double root",
                reciprocal(Expr::add([Expr::integer(1), sin.clone()])),
                "half-angle-sine-linear",
            ),
            (
                "cosine arctan",
                reciprocal(Expr::add([Expr::integer(2), cos.clone()])),
                "half-angle-cosine-linear",
            ),
            (
                "cosine log",
                reciprocal(Expr::add([
                    Expr::integer(1),
                    Expr::mul([Expr::integer(2), cos.clone()]),
                ])),
                "half-angle-cosine-linear",
            ),
            (
                "cosine constant double root",
                reciprocal(Expr::add([Expr::integer(1), cos.clone()])),
                "half-angle-cosine-linear",
            ),
            (
                "mixed arctan",
                reciprocal(Expr::add([
                    Expr::integer(3),
                    Expr::mul([Expr::integer(2), sin.clone()]),
                    cos.clone(),
                ])),
                "half-angle-sine-cosine-arctan",
            ),
            (
                "mixed linear log",
                reciprocal(Expr::add([
                    Expr::integer(1),
                    Expr::mul([Expr::integer(2), sin.clone()]),
                    cos.clone(),
                ])),
                "half-angle-sine-cosine-log",
            ),
            (
                "mixed double root",
                reciprocal(Expr::add([
                    Expr::integer(5),
                    Expr::mul([Expr::integer(3), sin.clone()]),
                    Expr::mul([Expr::integer(4), cos.clone()]),
                ])),
                "half-angle-sine-cosine-double-root",
            ),
            (
                "quadratic tangent arctan",
                reciprocal(Expr::add([
                    Expr::mul([Expr::integer(2), pow(sin.clone(), 2)]),
                    Expr::mul([Expr::integer(3), pow(cos.clone(), 2)]),
                ])),
                "half-angle-sin2-cos2",
            ),
            (
                "quadratic tangent log",
                reciprocal(Expr::add([
                    Expr::mul([Expr::integer(2), pow(sin.clone(), 2)]),
                    Expr::mul([Expr::integer(-3), pow(cos.clone(), 2)]),
                ])),
                "half-angle-sin2-cos2",
            ),
            (
                "quadratic sine monomial",
                reciprocal(Expr::mul([Expr::integer(3), pow(sin.clone(), 2)])),
                "half-angle-sin2-offset",
            ),
            (
                "quadratic cosine monomial",
                reciprocal(Expr::mul([Expr::integer(3), pow(cos.clone(), 2)])),
                "half-angle-cos2-offset",
            ),
            (
                "affine half angle",
                reciprocal(Expr::add([Expr::integer(2), Sin.at(&u)])),
                "half-angle-sine-linear",
            ),
            (
                "monomial sine",
                Expr::mul([x.clone(), Sin.at(&u)]),
                "monomial-times-sin-affine",
            ),
            (
                "monomial cosine",
                Expr::mul([pow(x.clone(), 3), Cos.at(&u)]),
                "monomial-times-cos-affine",
            ),
            (
                "sine negative cosine positive",
                Expr::mul([pow(sin.clone(), -2), cos.clone()]),
                "sin-cos-cot-csc-bridge",
            ),
            (
                "sine positive cosine negative",
                Expr::mul([sin.clone(), pow(cos.clone(), -2)]),
                "sin-cos-tan-sec-bridge",
            ),
            (
                "both reciprocal",
                Expr::mul([pow(sin.clone(), -2), pow(cos.clone(), -1)]),
                "sin-cos-sec-csc-bridge",
            ),
            (
                "tan signed secant",
                Expr::mul([pow(tan.clone(), 3), pow(sec.clone(), -3)]),
                "tan-sec-signed-power",
            ),
            (
                "tan unit index",
                Expr::mul([pow(tan.clone(), 2), pow(sec.clone(), -1)]),
                "tan-sec-unit-index",
            ),
            (
                "tan sign bridge",
                Expr::mul([pow(tan.clone(), -2), pow(sec.clone(), 3)]),
                "tan-sec-sign-bridge",
            ),
            (
                "cot signed cosecant",
                Expr::mul([pow(cot.clone(), 3), pow(csc.clone(), -3)]),
                "cot-csc-signed-power",
            ),
            (
                "cot unit index",
                Expr::mul([pow(cot.clone(), 2), pow(csc.clone(), -1)]),
                "cot-csc-unit-index",
            ),
            (
                "cot sign bridge",
                Expr::mul([pow(cot.clone(), -2), pow(csc.clone(), 3)]),
                "cot-csc-sign-bridge",
            ),
            (
                "secant cosecant",
                Expr::mul([pow(sec.clone(), 2), pow(csc.clone(), 3)]),
                "sec-csc-same-affine-powers",
            ),
            (
                "secant cosecant sign bridge",
                Expr::mul([pow(sec.clone(), -2), pow(csc.clone(), 3)]),
                "sec-csc-sign-bridge",
            ),
        ];
        let options = IntegrateOptions::default()
            .with_trace(true)
            .with_verification(VerificationMode::Both);
        let mut failures = Vec::new();
        for (name, integrand, rule) in cases {
            match integrate(&integrand, &Symbol::new("x"), &options) {
                Ok(result) => {
                    let solved = matches!(result.outcome(), IntegrateOutcome::Solved(_));
                    let verified = result
                        .verification()
                        .is_some_and(|report| report.is_verified());
                    let first = result
                        .trace()
                        .and_then(|trace| trace.steps().next())
                        .map(|step| step.rule_id());
                    if !solved || !verified || first != Some(rule) {
                        failures.push(format!(
                            "{name}: solved={solved} verified={verified} rule={first:?} result={result:?}"
                        ));
                    }
                }
                Err(error) => failures.push(format!("{name}: {error}")),
            }
        }
        assert!(failures.is_empty(), "\n{}", failures.join("\n"));
    }
}
