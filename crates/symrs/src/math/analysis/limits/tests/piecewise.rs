use super::*;
use crate::math::{
    Piecewise, PiecewiseEvaluation, PiecewiseLimitOutcome, piecewise_limit_at, real_power,
};
use crate::{Assumptions, Predicate};

fn conditional(source: &Expr, target: LimitTarget) -> Piecewise {
    let result =
        piecewise_limit_at(source, &Symbol::new("x"), target, LimitLimits::default()).unwrap();
    let PiecewiseLimitOutcome::Conditional(branches) = result else {
        panic!("expected a parameter split: {result:?}");
    };
    branches
}

fn facts(values: &[(&str, i64)]) -> Assumptions {
    let mut facts = Assumptions::new();
    for (name, value) in values {
        facts
            .assume(
                Predicate::equal(Expr::symbol(*name), Expr::integer(*value)),
                true,
            )
            .unwrap();
    }
    facts
}

fn selected(branches: &Piecewise, values: &[(&str, i64)]) -> Expr {
    let result = branches.evaluate(&facts(values));
    let PiecewiseEvaluation::Selected { value, .. } = result else {
        panic!("expected selection for {values:?}: {result:?}");
    };
    value
}

#[test]
fn exponential_rate_precedes_power_and_the_double_zero_is_one() {
    let (x, _) = variable();
    let power = real_power(x.clone(), Expr::symbol("a"));
    let exponential = Expr::apply("exp", [Expr::integer(-1) * Expr::symbol("b") * x]);
    let cases = conditional(&(power * exponential), LimitTarget::PositiveInfinity);
    for a in [-3, 0, 2] {
        for b in [-5, 0, 7] {
            let expected = match (-b, a) {
                (1.., _) | (0, 1..) => Expr::symbol("Infinity"),
                (0, 0) => Expr::integer(1),
                _ => Expr::integer(0),
            };
            assert_eq!(selected(&cases, &[("a", a), ("b", b)]), expected);
        }
    }
}

#[test]
fn right_power_at_zero_and_translated_symbolic_point_has_all_three_sign_cases() {
    let (x, _) = variable();
    let p = Expr::symbol("p");
    for (base, target) in [
        (x.clone(), rational_target(0, 1, LimitDirection::Right)),
        (
            &x - &p,
            LimitTarget::AtExpression {
                point: p.clone(),
                direction: LimitDirection::Right,
            },
        ),
    ] {
        let cases = conditional(&real_power(base, Expr::symbol("a")), target);
        for (a, expected) in [
            (-1, Expr::symbol("Infinity")),
            (0, Expr::integer(1)),
            (1, Expr::integer(0)),
        ] {
            assert_eq!(selected(&cases, &[("a", a)]), expected);
        }
    }
}

#[test]
fn symbolic_target_does_not_grant_an_approach_from_the_wrong_side() {
    let (x, _) = variable();
    let p = Expr::symbol("p");
    let a = Expr::symbol("a");
    let cases = conditional(
        &real_power(x, a.clone()),
        LimitTarget::AtExpression {
            point: p.clone(),
            direction: LimitDirection::Both,
        },
    );
    for value in [-2, 0] {
        assert!(matches!(
            cases.evaluate(&facts(&[("p", value)])),
            PiecewiseEvaluation::Undefined { .. }
        ));
    }
    assert_eq!(
        selected(&cases, &[("p", 2)]).without_conditions(),
        real_power(p, a).without_conditions()
    );
}

#[test]
fn parameter_split_never_discards_an_unproved_approach_guard() {
    let (x, variable) = variable();
    let guarded = real_power(x.clone(), Expr::symbol("a"))
        .with_domain_condition(DomainCondition::predicate("opaque", [x]));
    let outcome = piecewise_limit_at(
        &guarded,
        &variable,
        LimitTarget::PositiveInfinity,
        LimitLimits::default(),
    )
    .unwrap();
    assert!(matches!(outcome, PiecewiseLimitOutcome::Ordinary(_)));
}

#[test]
fn rate_assumptions_select_even_when_the_exponent_is_unknown() {
    use crate::math::piecewise_limit_at_with_assumptions;
    let (x, variable) = variable();
    let k = Expr::symbol("k");
    let source = real_power(x.clone(), Expr::symbol("a")) * Expr::apply("exp", [k.clone() * x]);
    let mut positive = Assumptions::new();
    positive.assume(Predicate::positive(k), true).unwrap();
    let split = piecewise_limit_at_with_assumptions(
        &source,
        &variable,
        LimitTarget::PositiveInfinity,
        LimitLimits::default(),
        &positive,
    )
    .unwrap();
    match split {
        PiecewiseLimitOutcome::Conditional(branches) => {
            assert_eq!(branches.default(), Some(&Expr::symbol("Infinity")));
            assert!(branches.branches().is_empty());
        }
        PiecewiseLimitOutcome::Ordinary(outcome) => {
            assert_general_value(*outcome, LimitValue::Infinite(LimitSign::Positive));
        }
    }
}

#[test]
fn parameter_conditions_survive_even_on_zero_branches() {
    let (x, _) = variable();
    let guard = DomainCondition::NonZero(Expr::symbol("c"));
    let source = real_power(x, Expr::symbol("a")).with_domain_condition(guard.clone());
    let branches = conditional(&source, rational_target(0, 1, LimitDirection::Right));
    let value = selected(&branches, &[("a", 1)]);
    assert!(value.is_zero());
    assert!(value.domain_conditions().contains(&guard));
}
