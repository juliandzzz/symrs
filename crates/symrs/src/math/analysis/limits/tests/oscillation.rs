use super::*;
use crate::math::AccumBounds;

fn bounds(expression: &Expr, target: LimitTarget, lower: i64, upper: i64) {
    let outcome = eval_general(expression, target, LimitLimits::default());
    let GeneralLimitOutcome::Certified(result) = outcome else {
        panic!("expected a certified oscillation: {outcome:?}");
    };
    assert_eq!(result.value, LimitValue::Divergent);
    assert_eq!(
        result.accumulation_bounds(),
        Some(&AccumBounds {
            lower: BigRational::from_integer(lower.into()),
            upper: BigRational::from_integer(upper.into()),
        })
    );
}

#[test]
fn shifted_scaled_harmonics_have_exact_cluster_intervals() {
    let (x, _) = variable();
    for head in ["sin", "cos"] {
        for target in [LimitTarget::PositiveInfinity, LimitTarget::NegativeInfinity] {
            let phase = Expr::integer(7) + Expr::integer(3) * &x;
            let amplitude = Expr::integer(-2) + power(x.clone(), -1);
            let source = Expr::integer(5) + amplitude * Expr::apply(head, [phase]);
            bounds(&source, target, 3, 7);
        }
        let phase = power(&x - &Expr::integer(2), -1);
        let source = Expr::integer(-4) + Expr::apply(head, [phase]);
        for side in [
            LimitDirection::Left,
            LimitDirection::Right,
            LimitDirection::Both,
        ] {
            bounds(&source, rational_target(2, 1, side), -5, -3);
        }
    }
}

#[test]
fn vanishing_envelope_squeezes_to_a_point_even_for_high_pole_orders() {
    let (x, _) = variable();
    for (order, decay) in [(8, 16), (64, 4096), (512, 1_000_000)] {
        let oscillation = Expr::apply("cos", [power(x.clone(), -order)]);
        let target = rational_target(0, 1, LimitDirection::Both);
        bounds(&oscillation, target.clone(), -1, 1);
        let source = Expr::integer(4) + power(x.clone(), decay) * oscillation;
        assert_general_finite(eval_general(&source, target, LimitLimits::default()), 4, 1);
    }
}

#[test]
fn no_interval_from_unproved_domains_or_correlated_phases() {
    let (x, _) = variable();
    let wave = Expr::apply("sin", [x.clone()]);
    for expression in [
        wave.clone() + Expr::apply("cos", [x.clone()]),
        wave.clone() * Expr::apply("sin", [Expr::integer(2) * &x]),
        wave.clone() * &x,
        wave.with_domain_condition(DomainCondition::predicate("opaque", [x.clone()])),
    ] {
        assert!(matches!(
            eval_general(
                &expression,
                LimitTarget::PositiveInfinity,
                LimitLimits::default()
            ),
            GeneralLimitOutcome::Unsupported | GeneralLimitOutcome::Unknown
        ));
    }
    let finite_phase = Expr::apply("cos", [power(x, -1)]);
    assert_general_finite(
        eval_general(
            &finite_phase,
            LimitTarget::PositiveInfinity,
            LimitLimits::default(),
        ),
        1,
        1,
    );
}
