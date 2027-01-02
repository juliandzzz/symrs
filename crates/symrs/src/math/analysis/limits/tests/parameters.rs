use super::*;

fn check_value(expression: &Expr, target: LimitTarget, expected: Expr) -> Expr {
    let outcome = eval_general(expression, target, LimitLimits::default());
    let GeneralLimitOutcome::Certified(CertifiedLimit {
        value: LimitValue::Finite(value),
        ..
    }) = outcome
    else {
        panic!("expected a finite limit, got {outcome:?}");
    };
    assert_eq!(value.without_conditions(), expected.without_conditions());
    value
}

#[test]
fn parametric_rational_limits_cancel_common_factors() {
    let (x, _) = variable();
    let p = Expr::symbol("p");
    let a = Expr::symbol("a");
    let parameter_factor = ratio(p.clone(), power(a, 2));
    let expression = ratio(
        Expr::mul([parameter_factor.clone(), power(x, 2)]),
        parameter_factor,
    );
    let value = check_value(
        &expression,
        rational_target(0, 1, LimitDirection::Both),
        Expr::integer(0),
    );
    assert!(
        value
            .domain_conditions()
            .contains(&DomainCondition::NonZero(p))
    );
}

#[test]
fn parametric_laurent_limits_at_infinity() {
    let (x, _) = variable();
    let p = Expr::symbol("p");
    check_value(
        &ratio(p.clone(), x.clone()),
        LimitTarget::PositiveInfinity,
        Expr::integer(0),
    );
    check_value(
        &ratio(
            Expr::mul([p.clone(), x.clone()]),
            Expr::mul([Expr::integer(2), x]),
        ),
        LimitTarget::PositiveInfinity,
        ratio(p, Expr::integer(2)),
    );
}

#[test]
fn parametric_leading_coefficient_requires_nonzero_not_sign() {
    let (x, _) = variable();
    let a = Expr::symbol("a");
    let b = Expr::symbol("b");
    let c = Expr::symbol("c");
    let d = Expr::symbol("d");
    let numerator = Expr::add([
        Expr::mul([a.clone(), power(x.clone(), 2)]),
        Expr::mul([b, x.clone()]),
    ]);
    let denominator = Expr::add([Expr::mul([c.clone(), power(x, 2)]), d]);
    let expression = ratio(numerator, denominator);
    assert_eq!(
        eval_general(
            &expression,
            LimitTarget::PositiveInfinity,
            LimitLimits::default()
        ),
        GeneralLimitOutcome::Unknown,
    );
    let guarded = expression.with_domain_condition(DomainCondition::NonZero(c.clone()));
    check_value(&guarded, LimitTarget::PositiveInfinity, ratio(a, c));
}

#[test]
fn removable_pole_at_symbolic_point() {
    let (x, _) = variable();
    let a = Expr::symbol("a");
    let numerator = Expr::add([
        power(x.clone(), 2),
        Expr::mul([Expr::integer(-1), power(a.clone(), 2)]),
    ]);
    let denominator = Expr::add([x, Expr::mul([Expr::integer(-1), a.clone()])]);
    let target = LimitTarget::AtExpression {
        point: a.clone(),
        direction: LimitDirection::Both,
    };
    check_value(
        &ratio(numerator, denominator),
        target,
        Expr::mul([Expr::integer(2), a]),
    );
}

#[test]
fn removable_sine_pole_with_parameter_factor() {
    let (x, _) = variable();
    let c = Expr::symbol("c");
    let expression = ratio(Expr::mul([c.clone(), Expr::apply("sin", [x.clone()])]), x);
    check_value(&expression, rational_target(0, 1, LimitDirection::Both), c);
}

#[test]
fn exponential_growth_requires_a_parameter_sign() {
    let (x, _) = variable();
    let a = Expr::symbol("a");
    let expression = Expr::apply("exp", [Expr::mul([a.clone(), x])]);
    let infinity = LimitTarget::PositiveInfinity;
    let work = LimitLimits::default();
    assert_eq!(
        eval_general(&expression, infinity.clone(), work),
        GeneralLimitOutcome::Unknown
    );
    let positive = expression
        .clone()
        .with_domain_condition(DomainCondition::predicate("real.positive", [a.clone()]));
    assert_general_value(
        eval_general(&positive, infinity.clone(), work),
        LimitValue::Infinite(LimitSign::Positive),
    );
    let negative =
        expression.with_domain_condition(DomainCondition::predicate("real.negative", [a]));
    assert_general_finite(eval_general(&negative, infinity, work), 0, 1);
}

#[test]
fn common_rational_factor_may_have_a_vanishing_leading_coefficient() {
    let (x, _) = variable();
    let a = Expr::symbol("a");
    let b = Expr::symbol("b");
    let factor = Expr::add([Expr::mul([a, x.clone()]), b.clone()]);
    let source = ratio(factor.clone(), Expr::mul([x, factor]))
        .with_domain_condition(DomainCondition::NonZero(b));
    check_value(&source, LimitTarget::PositiveInfinity, Expr::integer(0));
}

#[test]
fn symbolic_target_guards_apply_even_for_constant_functions() {
    let a = Expr::symbol("a");
    let target = LimitTarget::AtExpression {
        point: power(a.clone(), -1),
        direction: LimitDirection::Both,
    };
    let value = check_value(&Expr::integer(2), target, Expr::integer(2));
    assert!(
        value
            .domain_conditions()
            .contains(&DomainCondition::NonZero(a))
    );
}

#[test]
fn positive_and_negative_symbolic_powers_at_infinity_follow_their_sign() {
    use crate::{Assumptions, Predicate};
    let (x, variable) = variable();
    let a = Expr::symbol("a");
    let source = crate::math::real_power(x, a.clone());
    for (predicate, expected) in [
        (
            Predicate::positive(a.clone()),
            LimitValue::Infinite(LimitSign::Positive),
        ),
        (Predicate::negative(a), LimitValue::Finite(Expr::integer(0))),
    ] {
        let mut assumptions = Assumptions::new();
        assumptions.assume(predicate, true).unwrap();
        let outcome = super::super::limit_at_with_assumptions(
            &source,
            &variable,
            LimitTarget::PositiveInfinity,
            LimitLimits::default(),
            &assumptions,
        )
        .unwrap();
        if let LimitValue::Finite(expected) = expected {
            let GeneralLimitOutcome::Certified(result) = outcome else {
                panic!("expected a certified limit: {outcome:?}");
            };
            let LimitValue::Finite(actual) = result.value else {
                panic!("expected a finite limit");
            };
            assert_eq!(actual.without_conditions(), expected);
        } else {
            assert_general_value(outcome, expected);
        }
    }
}
