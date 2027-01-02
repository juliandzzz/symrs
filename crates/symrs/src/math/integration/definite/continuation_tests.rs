use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::One;
use symrs_algebra::{
    BinaryPrecision,
    ball::{self, RealBall},
};
use symrs_core::{CancellationToken, with_cancellation};

use crate::math::{
    Assumptions,
    cert::{AnalyticError, AnalyticPrimitive, FormalPrimitive},
    differentiate,
};
use crate::{DomainCondition, ExactConstant, Expr, Symbol};

use super::{
    DefiniteIntegralBound::Finite, DefiniteIntegralError, DefiniteIntegralOutcome,
    DefiniteIntegralUnsupported, definite_integral, definite_integral_with_bounds,
};

fn q(n: i64) -> BigRational {
    BigRational::from_integer(n.into())
}
fn pi() -> Expr {
    Expr::exact_constant(ExactConstant::Pi)
}
fn x() -> Expr {
    Expr::symbol("x")
}
fn reciprocal(value: Expr) -> Expr {
    Expr::pow(value, -1).unwrap()
}
fn lorentzian() -> Expr {
    -reciprocal(Expr::integer(1) + Expr::pow(x(), 2).unwrap())
}

fn assert_ball(value: &Expr, expected: &RealBall) {
    let enclosure = ball::enclose_expr(value, expected.precision()).unwrap();
    assert!(
        enclosure.overlaps(expected),
        "{value}: {enclosure:?} vs {expected:?}"
    );
    assert!(enclosure.width() < BigRational::new(1.into(), BigInt::one() << 88));
}

#[test]
fn atan_reciprocal_repairs_both_the_jump_and_the_missing_value() {
    let local = FormalPrimitive::certify(
        &lorentzian(),
        &Symbol::new("x"),
        Expr::arctan(reciprocal(x())),
    )
    .unwrap();
    let real = AnalyticPrimitive::on_real_interval(&local, q(-1), q(1)).unwrap();
    assert_eq!(real.formal(), &local);
    assert_eq!(real.domain().lower(), &q(-1));
    assert_eq!(real.domain().upper(), &q(1));
    let [cut] = real.branch_jumps() else {
        panic!("expected one chart transition")
    };
    assert!(cut.point().is_zero());
    assert_eq!(cut.correction(), &-pi());
    let minus_half_pi = Expr::rational(-1, 2).unwrap() * pi();
    assert_eq!(real.evaluate(&q(0)).unwrap(), minus_half_pi);
    assert_eq!(real.definite_integral().unwrap(), minus_half_pi);
    for (a, b) in [(-1, 0), (0, 1)] {
        let half = AnalyticPrimitive::on_real_interval(&local, q(a), q(b)).unwrap();
        assert_eq!(
            half.definite_integral().unwrap(),
            Expr::rational(-1, 4).unwrap() * pi()
        );
    }
    assert!(matches!(
        real.evaluate(&q(2)),
        Err(AnalyticError::OutsideInterval)
    ));
    assert!(matches!(
        AnalyticPrimitive::on_real_interval(&local, q(1), q(-1)),
        Err(AnalyticError::InvalidInterval)
    ));
}

#[test]
fn logarithmic_phase_crossing_corrects_two_pi_not_pi() {
    let phase = Expr::apply("ArcTan", [Expr::integer(-1), x()]);
    let local = FormalPrimitive::certify(&lorentzian(), &Symbol::new("x"), phase).unwrap();
    let real = AnalyticPrimitive::on_real_interval(&local, q(-1), q(1)).unwrap();
    assert_eq!(
        real.branch_jumps()[0].correction(),
        &(Expr::integer(-2) * pi())
    );
    assert_eq!(real.evaluate(&q(0)).unwrap(), -pi());
    let p = BinaryPrecision::new(128).unwrap();
    assert_ball(
        &real.definite_integral().unwrap(),
        &RealBall::pi(p).unwrap().div_int(-2).unwrap(),
    );
}

#[test]
fn irrational_chart_crossings_cancel_but_even_contacts_only_replace_the_value() {
    for (shift, count) in [(0, 1), (2, 2)] {
        let base = Expr::pow(x(), 2).unwrap() - Expr::integer(shift);
        let angle = Expr::arctan(reciprocal(base.clone()));
        let derivative =
            Expr::integer(-2) * x() * reciprocal(Expr::integer(1) + Expr::pow(base, 2).unwrap());
        let local = FormalPrimitive::certify(&derivative, &Symbol::new("x"), angle).unwrap();
        let real = AnalyticPrimitive::on_real_interval(&local, q(-2), q(2)).unwrap();
        assert_eq!(real.branch_jumps().len(), count);
        assert!(real.definite_integral().unwrap().is_zero());
        if shift == 0 {
            assert!(real.branch_jumps()[0].correction().is_zero());
            assert_eq!(
                real.evaluate(&q(0)).unwrap(),
                Expr::rational(1, 2).unwrap() * pi()
            );
        } else {
            assert_eq!(real.branch_jumps()[0].correction(), &pi());
            assert_eq!(real.branch_jumps()[1].correction(), &-pi());
        }
    }
}

#[test]
fn true_poles_and_original_guards_are_not_chart_holes() {
    let variable = Symbol::new("x");
    let guarded = lorentzian().with_domain_condition(DomainCondition::NonZero(x()));
    let local =
        FormalPrimitive::certify(&guarded, &variable, Expr::arctan(reciprocal(x()))).unwrap();
    assert!(AnalyticPrimitive::on_real_interval(&local, q(-1), q(1)).is_err());
    let log =
        FormalPrimitive::certify(&reciprocal(x()), &variable, Expr::apply("log", [x()])).unwrap();
    let absolute =
        FormalPrimitive::certify(&reciprocal(x()), &variable, Expr::log_abs(x())).unwrap();
    assert!(AnalyticPrimitive::on_real_interval(&log, q(-2), q(-1)).is_err());
    assert!(AnalyticPrimitive::on_real_interval(&absolute, q(-2), q(-1)).is_ok());
    for chart in [log, absolute] {
        assert!(AnalyticPrimitive::on_real_interval(&chart, q(-1), q(1)).is_err());
        assert!(AnalyticPrimitive::on_real_interval(&chart, q(0), q(1)).is_err());
        assert!(AnalyticPrimitive::on_real_interval(&chart, q(1), q(2)).is_ok());
    }
}

#[test]
fn radical_branch_requires_the_entire_interval_not_just_the_endpoints() {
    let variable = Symbol::new("x");
    let base = Expr::pow(x(), 2).unwrap() - Expr::rational(1, 4).unwrap();
    let root = Expr::pow_rational(base, BigRational::new(1.into(), 2.into())).unwrap();
    let derivative = differentiate(&root, &variable).unwrap();
    let local = FormalPrimitive::certify(&derivative, &variable, root).unwrap();
    assert!(AnalyticPrimitive::on_real_interval(&local, q(-1), q(1)).is_err());
    AnalyticPrimitive::on_real_interval(&local, q(1), q(2)).expect("the radicand stays positive");
}

fn periodic(integrand: &Expr, start: Expr, stop: Expr) -> Result<Expr, DefiniteIntegralError> {
    definite_integral_with_bounds(
        integrand,
        &Symbol::new("x"),
        Finite(&start),
        Finite(&stop),
        &Assumptions::new(),
    )
}

fn wave(a: i32, b: i32, c: i32) -> Expr {
    reciprocal(
        Expr::integer(a)
            + Expr::integer(b) * Expr::apply("cos", [x()])
            + Expr::integer(c) * Expr::apply("sin", [x()]),
    )
}

#[test]
fn periodic_half_angle_uses_weighted_projective_jumps() {
    let precision = BinaryPrecision::new(128).unwrap();
    let expected = RealBall::pi(precision)
        .unwrap()
        .mul_int(2)
        .div(&RealBall::from_integer(3, precision).sqrt().unwrap())
        .unwrap();
    let value = periodic(&wave(2, 1, 0), Expr::integer(0), Expr::integer(2) * pi()).unwrap();
    assert_ball(&value, &expected);
    assert_eq!(
        periodic(&wave(5, -3, 0), Expr::integer(0), Expr::integer(4) * pi()).unwrap(),
        pi()
    );
    assert_eq!(
        periodic(&wave(13, 3, 4), -pi(), pi()).unwrap(),
        Expr::rational(1, 6).unwrap() * pi()
    );
    assert_eq!(
        periodic(&wave(-5, 0, 3), pi(), Expr::integer(3) * pi()).unwrap(),
        Expr::rational(-1, 2).unwrap() * pi()
    );
}

#[test]
fn huge_turn_counts_are_exact_without_enumerating_periods() {
    for bits in [8, 64, 4096] {
        let n: BigInt = BigInt::one() << bits;
        assert_eq!(
            periodic(&wave(5, -3, 0), -pi(), Expr::integer(&n * 4 - 1) * pi()).unwrap(),
            Expr::integer(n) * pi()
        );
    }
}

#[test]
fn periodic_singularities_include_the_point_at_infinity() {
    for f in [wave(1, 1, 0), wave(1, -1, 0), wave(1, 2, 0), wave(0, 0, 1)] {
        assert!(matches!(
            periodic(&f, Expr::integer(0), Expr::integer(2) * pi()),
            Err(DefiniteIntegralError::Unsupported(
                DefiniteIntegralUnsupported::UncertifiedDomain
            ))
        ));
    }
    let guarded =
        wave(2, 1, 0).with_domain_condition(DomainCondition::NonZero(Expr::apply("sin", [x()])));
    assert!(periodic(&guarded, -pi(), pi()).is_err());
    assert!(matches!(
        periodic(&wave(2, 1, 0), pi(), -pi()),
        Err(DefiniteIntegralError::Unsupported(
            DefiniteIntegralUnsupported::InvalidInterval
        ))
    ));
}

#[test]
fn rational_definite_backend_accepts_irrational_arctangent_radii() {
    let source = reciprocal(Expr::integer(2) + Expr::pow(x(), 2).unwrap());
    let outcome = definite_integral(&source, &Symbol::new("x"), q(-1), q(1));
    let DefiniteIntegralOutcome::Finite(value) = outcome else {
        panic!("expected finite result: {outcome:?}")
    };
    let p = BinaryPrecision::new(128).unwrap();
    let root = RealBall::from_integer(2, p).sqrt().unwrap();
    assert_ball(
        value.value(),
        &root.mul(&root.recip().unwrap().atan().unwrap()),
    );
    assert!(value.certificate().branch_jumps().is_empty());
}

#[test]
fn cancellation_stops_continuation_before_root_work() {
    let local = FormalPrimitive::certify(
        &lorentzian(),
        &Symbol::new("x"),
        Expr::arctan(reciprocal(x())),
    )
    .unwrap();
    let token = CancellationToken::new();
    token.cancel();
    with_cancellation(&token, || {
        assert!(matches!(
            AnalyticPrimitive::on_real_interval(&local, q(-1), q(1)),
            Err(AnalyticError::Cancelled(_))
        ));
    });
}

#[test]
fn checked_real_traces_continue_across_long_pole_free_intervals() {
    for power in [4, 6] {
        let source = reciprocal(Expr::integer(1) + Expr::pow(x(), power).unwrap());
        let outcome = definite_integral(&source, &Symbol::new("x"), q(-20), q(20));
        let DefiniteIntegralOutcome::Finite(value) = outcome else {
            panic!("expected a pole-free trace: {outcome:?}")
        };
        assert!(!value.value().is_zero());
        assert!(!value.value().contains_symbol(&Symbol::new("x")));
        assert!(value.certificate().branch_jumps().is_empty());
    }
}
