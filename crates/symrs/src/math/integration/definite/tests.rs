use super::*;
use crate::ExprView;
use crate::RationalFunction;
use crate::math::differentiate;
use num_bigint::BigInt;
fn rational(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(BigInt::from(numerator), BigInt::from(denominator))
}

fn finite(outcome: DefiniteIntegralOutcome) -> FiniteDefiniteIntegral {
    match outcome {
        DefiniteIntegralOutcome::Finite(value) => value,
        other => panic!("expected a finite result, got {other:?}"),
    }
}

#[test]
fn polynomial_integral_has_exact_endpoint_value_and_derivative_certificate() {
    let x = Symbol::new("x");
    let result = finite(definite_integral(
        &Expr::symbol("x"),
        &x,
        rational(0, 1),
        rational(2, 1),
    ));

    assert_eq!(result.value(), &Expr::integer(2));
    let derivative = differentiate(result.certificate().antiderivative(), &x)
        .expect("differentiate the certificate antiderivative");
    assert_eq!(derivative, Expr::symbol("x"));
    assert_eq!(result.certificate().lower(), &rational(0, 1));
    assert_eq!(result.certificate().upper(), &rational(2, 1));
}

#[test]
fn checked_arctangent_family_returns_exact_inverse_trigonometric_value() {
    let x = Symbol::new("x");
    let denominator = Expr::add([
        Expr::integer(1),
        Expr::pow(Expr::symbol("x"), 2).expect("square"),
    ]);
    let integrand = Expr::pow(denominator, -1).expect("nonzero reciprocal");
    let result = finite(definite_integral(
        &integrand,
        &x,
        rational(0, 1),
        rational(1, 1),
    ));

    assert_eq!(
        result.certificate().method(),
        DefiniteIntegralMethod::ArctangentFamily
    );
    assert_eq!(result.value(), &Expr::arctan(Expr::integer(1)));
}

#[test]
fn rational_logarithmic_integral_is_finite_away_from_its_pole() {
    let x = Symbol::new("x");
    let integrand = Expr::pow(Expr::symbol("x"), -1).expect("nonzero reciprocal");
    let result = finite(definite_integral(
        &integrand,
        &x,
        rational(1, 1),
        rational(3, 1),
    ));

    assert_eq!(
        result.certificate().method(),
        DefiniteIntegralMethod::RationalBackend
    );
    assert!(
        matches!(result.value().view(), ExprView::Function { function, .. } if function.name() == "log_abs")
    );
}

#[test]
fn interior_rational_pole_is_never_integrated_across() {
    let x = Symbol::new("x");
    let denominator = Expr::add([Expr::symbol("x"), Expr::integer(-1)]);
    let integrand = Expr::pow(denominator, -1).expect("nonzero reciprocal");

    assert_eq!(
        definite_integral(&integrand, &x, rational(0, 1), rational(2, 1)),
        DefiniteIntegralOutcome::Divergent(DefiniteIntegralDivergence::InteriorPole),
    );
}

#[test]
fn irrational_denominator_roots_are_compared_exactly_to_rational_bounds() {
    let x = Symbol::new("x");
    let denominator = Expr::add([
        Expr::pow(Expr::symbol("x"), 2).expect("square"),
        Expr::integer(-2),
    ]);
    let integrand = Expr::pow(denominator, -1).expect("nonzero reciprocal");

    assert_eq!(
        definite_integral(&integrand, &x, rational(1, 1), rational(2, 1)),
        DefiniteIntegralOutcome::Divergent(DefiniteIntegralDivergence::InteriorPole),
    );
}

#[test]
fn endpoint_rational_poles_report_the_correct_endpoint() {
    let x = Symbol::new("x");
    let at_zero = Expr::pow(Expr::symbol("x"), -1).expect("nonzero reciprocal");
    assert_eq!(
        definite_integral(&at_zero, &x, rational(0, 1), rational(1, 1)),
        DefiniteIntegralOutcome::Divergent(DefiniteIntegralDivergence::EndpointBlowup {
            endpoint: DefiniteIntegralEndpoint::Lower,
        }),
    );

    let at_one = Expr::pow(Expr::add([Expr::symbol("x"), Expr::integer(-1)]), -1)
        .expect("nonzero reciprocal");
    assert_eq!(
        definite_integral(&at_one, &x, rational(0, 1), rational(1, 1)),
        DefiniteIntegralOutcome::Divergent(DefiniteIntegralDivergence::EndpointBlowup {
            endpoint: DefiniteIntegralEndpoint::Upper,
        }),
    );
}

#[test]
fn invalid_intervals_and_work_exhaustion_are_typed() {
    let x = Symbol::new("x");
    assert_eq!(
        definite_integral(&Expr::integer(1), &x, rational(1, 1), rational(1, 1)),
        DefiniteIntegralOutcome::Unsupported(DefiniteIntegralUnsupported::InvalidInterval),
    );

    let mut limits = DefiniteIntegralLimits::default();
    limits.integration.max_work = 0;
    assert!(matches!(
        definite_integral_with_limits(
            &Expr::integer(1),
            &x,
            rational(0, 1),
            rational(1, 1),
            limits,
        ),
        DefiniteIntegralOutcome::ResourceLimit(DefiniteIntegralResourceLimit::Work { limit: 0 }),
    ));
}

#[test]
fn laplace_polynomial_exponential_has_exact_formula_and_convergence_guard() {
    let time = Symbol::new("t");
    let frequency = Symbol::new("s");
    let t = Expr::symbol("t");
    let exponential = Expr::apply("exp", [Expr::mul([Expr::integer(-2), t.clone()])]);
    let integrand = Expr::mul([t, exponential]);
    let LaplaceTransformOutcome::Exact(result) = laplace_transform(&integrand, &time, &frequency)
    else {
        panic!("expected exact Laplace transform");
    };

    let denominator = Expr::add([Expr::symbol("s"), Expr::integer(2)]);
    let expected = Expr::pow(denominator, -2).expect("one repeated pole");
    assert_eq!(
        RationalFunction::from_expr_algebraic(result.expression()).expect("rational formula"),
        RationalFunction::from_expr_algebraic(&expected).expect("expected rational formula"),
    );
    assert!(matches!(
        result.certificate().domain_condition(),
        Some(DomainCondition::Predicate { name, args })
            if name.as_ref() == LAPLACE_CONVERGENCE_DOMAIN_PREDICATE
                && args.len() == 2
                && args[0] == Expr::symbol("s")
                && args[1] == Expr::integer(-2)
    ));
}

#[test]
fn inverse_laplace_certifies_one_pole_round_trip_and_time_domain() {
    let frequency = Symbol::new("s");
    let time = Symbol::new("t");
    let source = Expr::mul([Expr::symbol("t"), Expr::apply("exp", [Expr::symbol("t")])]);
    let LaplaceTransformOutcome::Exact(forward) = laplace_transform(&source, &time, &frequency)
    else {
        panic!("expected exact forward transform");
    };
    let outcome = inverse_laplace_transform(forward.expression(), &frequency, &time);
    let LaplaceTransformOutcome::Exact(result) = outcome else {
        panic!("expected exact one-pole inverse, got {outcome:?}");
    };

    let expected = Expr::mul([Expr::symbol("t"), Expr::apply("exp", [Expr::symbol("t")])])
        .with_domain_condition(DomainCondition::predicate(
            LAPLACE_TIME_DOMAIN_PREDICATE,
            [Expr::symbol("t")],
        ));
    assert_eq!(result.expression(), &expected);
    assert_eq!(
        result.certificate().direction(),
        LaplaceTransformDirection::InverseOnePole,
    );
    assert!(matches!(
        result.certificate().domain_condition(),
        Some(DomainCondition::Predicate { name, args })
            if name.as_ref() == LAPLACE_TIME_DOMAIN_PREDICATE
                && args.len() == 1
                && args[0] == Expr::symbol("t")
    ));
}

#[test]
fn inverse_laplace_rejects_shapes_outside_the_forward_image() {
    let frequency = Symbol::new("s");
    let time = Symbol::new("t");
    let denominator = Expr::add([
        Expr::pow(Expr::symbol("s"), 2).expect("square"),
        Expr::integer(1),
    ]);
    let input = Expr::pow(denominator, -1).expect("nonzero reciprocal");

    assert_eq!(
        inverse_laplace_transform(&input, &frequency, &time),
        LaplaceTransformOutcome::Unsupported(DefiniteIntegralUnsupported::InverseLaplaceInput),
    );

    let linear_pole = Expr::add([Expr::symbol("s"), Expr::integer(-1)]);
    let unrelated_guard = Expr::pow(linear_pole, -2)
        .expect("one repeated pole")
        .with_domain_condition(DomainCondition::NonZero(Expr::add([
            Expr::symbol("s"),
            Expr::integer(-2),
        ])));
    assert_eq!(
        inverse_laplace_transform(&unrelated_guard, &frequency, &time),
        LaplaceTransformOutcome::Unsupported(DefiniteIntegralUnsupported::InverseLaplaceInput),
    );

    let guarded_zero = Expr::integer(0).with_domain_condition(DomainCondition::predicate(
        "unrelated_condition",
        [Expr::symbol("s")],
    ));
    assert_eq!(
        inverse_laplace_transform(&guarded_zero, &frequency, &time),
        LaplaceTransformOutcome::Unsupported(DefiniteIntegralUnsupported::InverseLaplaceInput),
    );
}

#[test]
fn laplace_rejects_non_linear_exponential_rates() {
    let time = Symbol::new("t");
    let frequency = Symbol::new("s");
    let exponent = Expr::pow(Expr::symbol("t"), 2).expect("square");
    let input = Expr::apply("exp", [exponent]);

    assert_eq!(
        laplace_transform(&input, &time, &frequency),
        LaplaceTransformOutcome::Unsupported(DefiniteIntegralUnsupported::LaplaceInput),
    );
}

#[test]
fn multivariate_polynomial_and_separable_rational_definite_integrals_work() {
    let x = Expr::symbol("x");
    let u = Symbol::new("u");
    let u_expr = Expr::symbol("u");
    let integrand = Expr::mul([
        Expr::pow(x.clone(), 2).expect("x^2"),
        Expr::pow(u_expr.clone(), 2).expect("u^2"),
    ]);
    let result = finite(definite_integral(
        &integrand,
        &u,
        rational(-1, 1),
        rational(1, 1),
    ));
    assert_eq!(
        result.value(),
        &Expr::mul([
            Expr::rational(2, 3).expect("2/3"),
            Expr::pow(x.clone(), 2).expect("x^2"),
        ]),
    );

    // Separable univariate denominator with symbolic parameter in numerator
    let den = Expr::add([Expr::integer(1), Expr::pow(u_expr, 2).expect("u^2")]);
    let sep = Expr::mul([x.clone(), Expr::pow(den, -1).expect("reciprocal")]);
    let sep_res = finite(definite_integral(&sep, &u, rational(0, 1), rational(1, 1)));
    assert_eq!(
        sep_res.value(),
        &Expr::mul([x, Expr::arctan(Expr::integer(1))]),
    );
}

#[test]
fn removable_endpoint_pole_in_rational_definite_integral_cancels() {
    let x = Symbol::new("x");
    let x_expr = Expr::symbol("x");
    let d = Expr::add([
        Expr::pow(x_expr.clone(), 2).expect("x^2"),
        Expr::integer(-1),
    ]);
    let integrand = Expr::mul([d.clone(), Expr::pow(d, -1).expect("1/(x^2-1)")]);
    let result = finite(definite_integral(
        &integrand,
        &x,
        rational(-1, 1),
        rational(1, 1),
    ));
    assert_eq!(result.value(), &Expr::integer(2));
}
