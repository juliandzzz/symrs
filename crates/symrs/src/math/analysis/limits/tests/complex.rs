use super::*;
use crate::math::complex::RiemannPoint;
use crate::math::{GaussianRational, complex_limit_at, complex_limit_at_angle};

fn z(real: i64, imaginary: i64) -> GaussianRational {
    GaussianRational::new(
        BigRational::from_integer(real.into()),
        BigRational::from_integer(imaginary.into()),
    )
    .unwrap()
}

#[test]
fn complex_conjugate_ratio_keeps_the_ray_and_the_finite_center() {
    let (x, variable) = variable();
    let point = z(2, -3);
    for target in [RiemannPoint::Finite(point.clone()), RiemannPoint::Infinity] {
        let base = match &target {
            RiemannPoint::Finite(center) => &x - &center.to_expr(),
            RiemannPoint::Infinity => x.clone(),
        };
        let source = ratio(base.clone(), Expr::apply("Conjugate", [base]));
        for direction in [z(1, 0), z(0, -2), z(3, 4), z(-5, 12)] {
            let result = complex_limit_at(
                &source,
                &variable,
                &target,
                &direction,
                LimitLimits::default(),
            )
            .unwrap();
            let expected = direction.try_div(&direction.conjugate()).unwrap();
            assert_eq!(
                result.finite_value(),
                Some(expected.to_expr()),
                "{result:?}"
            );
        }
    }
}

#[test]
fn complex_pole_and_oscillation_retain_component_certificates() {
    let (x, variable) = variable();
    let pole = complex_limit_at(
        &power(x.clone(), -1),
        &variable,
        &RiemannPoint::Finite(z(0, 0)),
        &z(0, 1),
        LimitLimits::default(),
    )
    .unwrap();
    assert!(pole.finite_value().is_none());
    assert_general_finite(pole.real, 0, 1);
    assert_general_value(pole.imaginary, LimitValue::Infinite(LimitSign::Negative));
    let source = Expr::apply("exp", [x]);
    let result = complex_limit_at(
        &source,
        &variable,
        &RiemannPoint::Infinity,
        &z(0, 1),
        LimitLimits::default(),
    )
    .unwrap();
    for component in [result.real, result.imaginary] {
        let GeneralLimitOutcome::Certified(limit) = component else {
            panic!("expected divergence: {component:?}");
        };
        assert_eq!(limit.value, LimitValue::Divergent);
        assert!(limit.accumulation_bounds().is_some());
    }
}

#[test]
fn complex_ray_rejects_zero_and_transports_cancelled_denominators() {
    let (x, variable) = variable();
    let origin = RiemannPoint::Finite(z(0, 0));
    let limits = LimitLimits::default();
    assert_eq!(
        complex_limit_at(&x, &variable, &origin, &z(0, 0), limits),
        Err(LimitError::ZeroDirection)
    );
    let source = Expr::integer(1).with_domain_condition(DomainCondition::NonZero(
        &x + &Expr::apply("Conjugate", [x.clone()]),
    ));
    let result = complex_limit_at(&source, &variable, &origin, &z(0, 1), limits).unwrap();
    assert!(matches!(result.real, GeneralLimitOutcome::NoApproach(_)));
    assert!(matches!(
        result.imaginary,
        GeneralLimitOutcome::NoApproach(_)
    ));
    let unit = ratio(x.clone(), Expr::apply("Abs", [x]));
    let result = complex_limit_at(&unit, &variable, &origin, &z(3, 4), limits).unwrap();
    assert_eq!(
        result.finite_value(),
        Some(z(3, 4).try_div(&z(5, 0)).unwrap().to_expr()),
        "{result:?}"
    );
}

#[test]
fn normalized_rays_retain_real_symbolic_angles_at_finite_and_infinite_targets() {
    let (x, variable) = variable();
    let theta = Expr::symbol("theta");
    let i = Expr::exact_constant(crate::ExactConstant::ImaginaryUnit);
    let direction = Expr::apply("cos", [theta.clone()]) + &i * Expr::apply("sin", [theta.clone()]);
    let twice = Expr::integer(2) * &theta;
    let double = Expr::apply("cos", [twice.clone()]) + &i * Expr::apply("sin", [twice.clone()]);
    let half_pi = Expr::rational(1, 2).unwrap() * Expr::exact_constant(crate::ExactConstant::Pi);
    for target in [RiemannPoint::Finite(z(1, -2)), RiemannPoint::Infinity] {
        let base = match &target {
            RiemannPoint::Finite(center) => &x - &center.to_expr(),
            RiemannPoint::Infinity => x.clone(),
        };
        let unit = ratio(base.clone(), Expr::apply("Abs", [base]));
        for (angle, expected) in [(&theta, &direction), (&twice, &double), (&half_pi, &i)] {
            let result =
                complex_limit_at_angle(&unit, &variable, &target, angle, LimitLimits::default())
                    .unwrap();
            assert_eq!(result.finite_value().as_ref(), Some(expected), "{result:?}");
        }
    }
    for invalid in [x.clone(), i] {
        let result = complex_limit_at_angle(
            &x,
            &variable,
            &RiemannPoint::Infinity,
            &invalid,
            LimitLimits::default(),
        )
        .unwrap();
        assert_eq!(result.real, GeneralLimitOutcome::Unsupported);
    }
}

#[test]
fn complex_ray_magnitude_does_not_change_the_limit_at_large_exact_scales() {
    let (x, variable) = variable();
    let source = ratio(x.clone(), Expr::apply("Conjugate", [x]));
    for bits in [16usize, 256, 4096] {
        let scale = BigInt::from(1) << bits;
        let direction = GaussianRational::new(
            BigRational::from_integer(&scale * 3),
            BigRational::from_integer(&scale * 4),
        )
        .unwrap();
        let result = complex_limit_at(
            &source,
            &variable,
            &RiemannPoint::Infinity,
            &direction,
            LimitLimits::default(),
        )
        .unwrap();
        assert_eq!(
            result.finite_value(),
            Some(z(-7, 24).try_div(&z(25, 0)).unwrap().to_expr())
        );
    }
}
