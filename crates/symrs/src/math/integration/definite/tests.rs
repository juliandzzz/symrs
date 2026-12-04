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

#[test]
fn symbolic_power_uses_the_positive_endpoint_fact_and_keeps_the_exceptional_exponent_guard() {
    use crate::math::{Assumptions, REAL_POSITIVE_DOMAIN_PREDICATE, real_power};
    use DefiniteIntegralBound::Finite;

    let t = Expr::symbol("t");
    let a = Expr::symbol("a");
    let upper = Expr::symbol("U");
    let positive = DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [upper.clone()]);
    let guarded_upper = upper.with_domain_condition(positive.clone());
    let one = Expr::integer(1);
    let source = &a * real_power(t.clone(), -&a);
    let result = definite_integral_with_bounds(
        &source,
        t.as_symbol().unwrap(),
        Finite(&one),
        Finite(&guarded_upper),
        &Assumptions::new(),
    )
    .unwrap();
    let shifted = one - &a;
    let coefficient = a * Expr::pow(shifted.clone(), -1).unwrap();
    let expected = &coefficient * real_power(upper, shifted.clone()) - &coefficient;
    assert_eq!(result.without_conditions(), expected.without_conditions());
    assert!(result.domain_conditions().contains(&positive));
    assert!(
        result
            .domain_conditions()
            .contains(&DomainCondition::NonZero(shifted))
    );
}

#[test]
fn symbolic_reciprocal_bound_retains_its_domain_even_without_an_ordering_fact() {
    use crate::math::Assumptions;
    use DefiniteIntegralBound::Finite;

    let t = Expr::symbol("t");
    let u = Expr::symbol("u");
    let upper = Expr::pow(u.clone(), -1).unwrap();
    let result = definite_integral_with_bounds(
        &t,
        t.as_symbol().unwrap(),
        Finite(&Expr::integer(0)),
        Finite(&upper),
        &Assumptions::new(),
    )
    .unwrap();
    let expected = Expr::rational(1, 2).unwrap() * Expr::pow(u.clone(), -2).unwrap();
    assert_eq!(result.without_conditions(), expected.without_conditions());
    assert!(
        result
            .domain_conditions()
            .contains(&DomainCondition::NonZero(u))
    );
}

#[test]
fn guarded_power_tail_certifies_parameter_decay_without_ignoring_nested_domain_guards() {
    use crate::math::{
        Assumptions, Predicate, REAL_POSITIVE_DOMAIN_PREDICATE, REAL_POWER_DOMAIN_PREDICATE,
        real_power,
    };
    use DefiniteIntegralBound::{Finite, PositiveInfinity};

    let t = Expr::symbol("t");
    let a = Expr::symbol("a");
    let upper = Expr::symbol("U");
    let parameter_marker =
        |symbol: &Expr| DomainCondition::predicate("test.parameter_declaration", [symbol.clone()]);
    let guarded_t = t.with_domain_condition(DomainCondition::predicate(
        REAL_POSITIVE_DOMAIN_PREDICATE,
        [t.clone()],
    ));
    let guarded_a = a.with_domain_condition(parameter_marker(&a));
    let guarded_upper = upper.with_domain_condition(parameter_marker(&upper));
    let exponent = -&guarded_a - Expr::integer(1);
    let source = &guarded_a * real_power(guarded_t.clone(), exponent.clone());
    let var = t.as_symbol().unwrap();
    let mut facts = Assumptions::new();
    facts
        .assume(Predicate::positive(upper.clone()), true)
        .unwrap();
    assert!(matches!(
        definite_integral_with_bounds(
            &source,
            var,
            Finite(&guarded_upper),
            PositiveInfinity,
            &facts
        ),
        Err(DefiniteIntegralError::Unsupported(
            DefiniteIntegralUnsupported::EndpointLimit {
                endpoint: DefiniteIntegralEndpoint::Upper,
            }
        ))
    ));
    facts.assume(Predicate::positive(a.clone()), true).unwrap();
    let value = definite_integral_with_bounds(
        &source,
        var,
        Finite(&guarded_upper),
        PositiveInfinity,
        &facts,
    )
    .unwrap();
    assert_eq!(
        value.without_conditions(),
        real_power(upper.clone(), -&a).without_conditions()
    );
    let guards = value.domain_conditions();
    assert!(guards.contains(&parameter_marker(&a)));
    assert!(guards.contains(&parameter_marker(&upper)));
    assert!(guards.iter().any(|guard| matches!(
        guard,
        DomainCondition::Predicate { name, args }
            if name.as_ref() == REAL_POWER_DOMAIN_PREDICATE
                && args.iter().map(Expr::without_conditions).eq([upper.clone(), -&a])
    )));

    let opaque_dummy_guard = parameter_marker(&t);
    let opaque_source = guarded_a
        * real_power(
            guarded_t.with_domain_condition(opaque_dummy_guard.clone()),
            exponent,
        );
    assert!(
        opaque_source
            .domain_conditions()
            .contains(&opaque_dummy_guard)
    );
    assert!(matches!(
        definite_integral_with_bounds(
            &opaque_source,
            var,
            Finite(&guarded_upper),
            PositiveInfinity,
            &facts
        ),
        Err(DefiniteIntegralError::Unsupported(
            DefiniteIntegralUnsupported::UncertifiedDomain
        ))
    ));
}

#[test]
fn signed_limits_handle_decay_at_each_endpoint_and_on_the_whole_line() {
    use crate::ExactConstant;
    use crate::math::Assumptions;
    use DefiniteIntegralBound::{Finite, NegativeInfinity, PositiveInfinity};

    let t = Expr::symbol("t");
    let var = t.as_symbol().unwrap();
    let zero = Expr::integer(0);
    let unit = Expr::integer(1);
    let facts = Assumptions::new();
    let negative_exp = Expr::apply("exp", [-&t]);
    let positive_exp = Expr::apply("exp", [t.clone()]);
    let cauchy = Expr::pow(&unit + Expr::pow(t.clone(), 2).unwrap(), -1).unwrap();
    assert_eq!(
        definite_integral_with_bounds(&negative_exp, var, Finite(&zero), PositiveInfinity, &facts)
            .unwrap(),
        unit
    );
    assert_eq!(
        definite_integral_with_bounds(&positive_exp, var, NegativeInfinity, Finite(&zero), &facts)
            .unwrap(),
        unit
    );
    assert_eq!(
        definite_integral_with_bounds(&cauchy, var, NegativeInfinity, PositiveInfinity, &facts)
            .unwrap(),
        Expr::exact_constant(ExactConstant::Pi)
    );
}

#[test]
fn proved_tail_divergence_and_poles_are_distinct_from_unknown_domain() {
    use crate::math::Assumptions;
    use DefiniteIntegralBound::{Finite, NegativeInfinity, PositiveInfinity};

    let t = Expr::symbol("t");
    let var = t.as_symbol().unwrap();
    let upper = Expr::symbol("U");
    let facts = Assumptions::new();
    let one = Expr::integer(1);
    let reciprocal = Expr::pow(t.clone(), -1).unwrap();
    let positive_exp = Expr::apply("exp", [t.clone()]);
    assert!(matches!(
        definite_integral_with_bounds(
            &positive_exp,
            var,
            NegativeInfinity,
            PositiveInfinity,
            &facts
        ),
        Err(DefiniteIntegralError::Divergent(
            DefiniteIntegralDivergence::InfiniteEndpoint {
                endpoint: DefiniteIntegralEndpoint::Upper
            }
        ))
    ));
    assert!(matches!(
        definite_integral_with_bounds(&reciprocal, var, NegativeInfinity, PositiveInfinity, &facts),
        Err(DefiniteIntegralError::Divergent(
            DefiniteIntegralDivergence::InteriorPole
        ))
    ));
    assert!(matches!(
        definite_integral_with_bounds(&reciprocal, var, Finite(&one), Finite(&upper), &facts),
        Err(DefiniteIntegralError::Unsupported(
            DefiniteIntegralUnsupported::UncertifiedDomain
        ))
    ));
    assert!(matches!(
        definite_integral_with_bounds(&reciprocal, var, Finite(&one), PositiveInfinity, &facts),
        Err(DefiniteIntegralError::Divergent(
            DefiniteIntegralDivergence::InfiniteEndpoint {
                endpoint: DefiniteIntegralEndpoint::Upper
            }
        ))
    ));
}

#[test]
fn variable_dependent_guard_on_a_bound_is_rejected_after_value_cancellation() {
    use crate::math::Assumptions;
    use DefiniteIntegralBound::Finite;

    let t = Expr::symbol("t");
    let hidden_dependency =
        Expr::integer(1).with_domain_condition(DomainCondition::NonZero(t.clone()));
    assert!(matches!(
        definite_integral_with_bounds(
            &t,
            t.as_symbol().unwrap(),
            Finite(&Expr::integer(0)),
            Finite(&hidden_dependency),
            &Assumptions::new()
        ),
        Err(DefiniteIntegralError::Unsupported(
            DefiniteIntegralUnsupported::VariableInBound
        ))
    ));
}

#[test]
fn variable_domain_restriction_is_not_used_as_a_global_parameter_assumption() {
    use crate::math::{Assumptions, REAL_POSITIVE_DOMAIN_PREDICATE};
    use DefiniteIntegralBound::Finite;

    let t = Expr::symbol("t");
    let source = t.with_domain_condition(DomainCondition::predicate(
        REAL_POSITIVE_DOMAIN_PREDICATE,
        [t.clone()],
    ));
    let facts = Assumptions::new();
    let var = t.as_symbol().unwrap();
    let one = Expr::integer(1);
    let three = Expr::integer(3);
    assert!(matches!(
        definite_integral_with_bounds(&source, var, Finite(&(-&one)), Finite(&one), &facts),
        Err(DefiniteIntegralError::Unsupported(
            DefiniteIntegralUnsupported::UncertifiedDomain
        ))
    ));
    assert_eq!(
        definite_integral_with_bounds(&source, var, Finite(&one), Finite(&three), &facts).unwrap(),
        Expr::integer(4)
    );
}
