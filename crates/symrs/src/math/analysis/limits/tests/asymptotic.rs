use super::*;

#[test]
fn gruntz_compares_exponential_power_and_logarithmic_scales() {
    let (x, _) = variable();
    let exp = Expr::apply("exp", [x.clone()]);
    let decaying_exp = Expr::apply("exp", [Expr::mul([Expr::integer(-1), x.clone()])]);
    let cases = [
        (Expr::mul([power(x.clone(), 5), decaying_exp]), 0),
        (
            ratio(
                Expr::add([exp.clone(), power(x.clone(), 5)]),
                Expr::add([exp, Expr::mul([Expr::integer(-1), power(x.clone(), 3)])]),
            ),
            1,
        ),
        (
            ratio(
                power(Expr::apply("log", [x.clone()]), 12),
                Expr::pow_rational(x.clone(), BigRational::new(1.into(), 2.into())).unwrap(),
            ),
            0,
        ),
    ];
    for (expression, expected) in cases {
        let certificate = assert_general_finite(
            eval_general(
                &expression,
                LimitTarget::PositiveInfinity,
                LimitLimits::default(),
            ),
            expected,
            1,
        );
        assert!(matches!(
            certificate.evidence,
            LimitCertificateEvidence::AsymptoticComparison {
                local_side: LimitDirection::Right,
                leading_term: Some(_),
                ..
            }
        ));
    }
}

#[test]
fn gruntz_compares_polynomial_phases_after_their_fastest_terms_cancel() {
    let (x, _) = variable();
    let square = power(x.clone(), 2);
    let positive = Expr::apply("exp", [square.clone()]);
    let smaller = Expr::apply(
        "exp",
        [Expr::add([
            square,
            Expr::mul([Expr::integer(-1), x.clone()]),
        ])],
    );
    assert_general_finite(
        eval_general(
            &ratio(smaller.clone(), positive.clone()),
            LimitTarget::PositiveInfinity,
            LimitLimits::default(),
        ),
        0,
        1,
    );
    assert_general_value(
        eval_general(
            &ratio(positive, smaller),
            LimitTarget::PositiveInfinity,
            LimitLimits::default(),
        ),
        LimitValue::Infinite(LimitSign::Positive),
    );
    let distance = Expr::add([x, Expr::integer(-2)]);
    let two_sided_decay = Expr::apply("exp", [Expr::mul([Expr::integer(-1), power(distance, -2)])]);
    assert_general_finite(
        eval_general(
            &two_sided_decay,
            rational_target(2, 1, LimitDirection::Both),
            LimitLimits::default(),
        ),
        0,
        1,
    );
}

#[test]
fn gruntz_expands_cancellation_only_as_far_as_the_taylor_budget_allows() {
    let (x, _) = variable();
    let exp_x = Expr::apply("exp", [x.clone()]);
    let exp_neg_x = Expr::apply("exp", [Expr::mul([Expr::integer(-1), x.clone()])]);
    let first = Expr::add([
        Expr::apply("exp", [Expr::add([x.clone(), exp_neg_x.clone()])]),
        Expr::mul([Expr::integer(-1), exp_x.clone()]),
    ]);
    let certificate = assert_general_finite(
        eval_general(
            &first,
            LimitTarget::PositiveInfinity,
            LimitLimits::default(),
        ),
        1,
        1,
    );
    assert_eq!(
        certificate.evidence,
        LimitCertificateEvidence::AsymptoticComparison {
            local_side: LimitDirection::Right,
            parameter: Symbol::new("x"),
            leading_term: Some(Expr::integer(1)),
            remainder_order: Some(exp_neg_x.clone()),
            expanded_through: 1,
            checked_domain_conditions: vec![DomainCondition::NonZero(x.clone())],
        }
    );

    assert_eq!(
        eval_general(
            &first,
            LimitTarget::PositiveInfinity,
            LimitLimits {
                max_expression_nodes: 16,
                ..LimitLimits::default()
            }
        ),
        GeneralLimitOutcome::ResourceLimit,
    );

    let second = Expr::mul([
        power(exp_x, 2),
        Expr::add([
            Expr::apply("exp", [exp_neg_x.clone()]),
            Expr::integer(-1),
            Expr::mul([Expr::integer(-1), exp_neg_x]),
        ]),
    ]);
    assert_eq!(
        eval_general(
            &second,
            LimitTarget::PositiveInfinity,
            LimitLimits {
                max_taylor_order: 1,
                ..LimitLimits::default()
            }
        ),
        GeneralLimitOutcome::Unknown,
    );
    assert_general_finite(
        eval_general(
            &second,
            LimitTarget::PositiveInfinity,
            LimitLimits::default(),
        ),
        1,
        2,
    );
}

#[test]
fn general_limits_compose_real_power_and_small_exponential_corrections() {
    let (x, _) = variable();
    let inverse_x = power(x.clone(), -1);
    let variable_power =
        crate::math::real_power(Expr::add([Expr::integer(1), inverse_x.clone()]), x.clone());
    assert_general_value(
        eval_general(
            &variable_power,
            LimitTarget::PositiveInfinity,
            LimitLimits::default(),
        ),
        LimitValue::Finite(Expr::apply("exp", [Expr::integer(1)])),
    );
    let exponential_increment = Expr::mul([
        x,
        Expr::add([Expr::apply("exp", [inverse_x]), Expr::integer(-1)]),
    ]);
    assert_general_finite(
        eval_general(
            &exponential_increment,
            LimitTarget::PositiveInfinity,
            LimitLimits::default(),
        ),
        1,
        1,
    );
}

#[test]
fn gruntz_maps_negative_infinity_and_each_finite_side() {
    let (x, _) = variable();
    let exp = Expr::apply("exp", [x.clone()]);
    assert_general_finite(
        eval_general(&exp, LimitTarget::NegativeInfinity, LimitLimits::default()),
        0,
        1,
    );
    let distance = Expr::add([x, Expr::integer(-2)]);
    let essential = Expr::apply("exp", [power(distance, -1)]);
    let result = try_eval_general(
        &essential,
        rational_target(2, 1, LimitDirection::Both),
        LimitLimits::default(),
    );
    let Err(LimitError::TwoSidedMismatch { left, right }) = result else {
        panic!("expected a certified mismatch, got {result:?}");
    };
    assert_eq!(left.value, LimitValue::Finite(Expr::integer(0)));
    assert_eq!(right.value, LimitValue::Infinite(LimitSign::Positive));
}

#[test]
fn gruntz_requires_original_guards_even_after_cancellation() {
    let (x, _) = variable();
    let guarded = Expr::apply("exp", [Expr::mul([Expr::integer(-1), x.clone()])]);
    let cancelled = ratio(guarded.clone(), guarded.clone());
    assert_eq!(cancelled.as_rational(), Expr::integer(1).as_rational());
    assert!(matches!(
        assert_general_finite(
            eval_general(&cancelled, LimitTarget::PositiveInfinity, LimitLimits::default()),
            1, 1,
        ).evidence,
        LimitCertificateEvidence::AsymptoticComparison { checked_domain_conditions, .. }
            if checked_domain_conditions.contains(&DomainCondition::NonZero(
                Expr::apply("exp", [-power(x.clone(), -1)]).without_conditions()
            ))
    ));
    let opaque = guarded
        .clone()
        .with_domain_condition(DomainCondition::predicate(
            "tests::opaque_gruntz_condition",
            [x.clone()],
        ));
    assert_eq!(
        eval_general(
            &opaque,
            LimitTarget::PositiveInfinity,
            LimitLimits::default()
        ),
        GeneralLimitOutcome::Unknown,
    );
    let rejected = cancelled.with_domain_condition(DomainCondition::predicate(
        crate::math::REAL_POSITIVE_DOMAIN_PREDICATE,
        [Expr::mul([Expr::integer(-1), guarded])],
    ));
    assert!(matches!(
        eval_general(
            &rejected,
            LimitTarget::PositiveInfinity,
            LimitLimits::default()
        ),
        GeneralLimitOutcome::NoApproach(LimitCertificate {
            evidence: LimitCertificateEvidence::NoApproach {
                failed_condition: Some(_),
                ..
            },
            ..
        }),
    ));
    let unsupported = Expr::apply("exp", [Expr::apply("sin", [x])]);
    assert_eq!(
        eval_general(
            &unsupported,
            LimitTarget::PositiveInfinity,
            LimitLimits::default()
        ),
        GeneralLimitOutcome::Unsupported,
    );
}

#[test]
fn exponential_difference_resolves_cancellation_below_all_inverse_powers() {
    let (x, _) = variable();
    let reciprocal = power(x.clone(), -1);
    let delta = Expr::apply("exp", [-&x]);
    let delta_exp = Expr::apply("exp", [&reciprocal - delta]);
    let base_exp = Expr::apply("exp", [reciprocal]);
    let source = Expr::apply("exp", [x]) * (delta_exp - base_exp);
    assert_general_finite(
        eval_general(
            &source,
            LimitTarget::PositiveInfinity,
            LimitLimits::default(),
        ),
        -1,
        1,
    );
}

#[test]
fn bounded_oscillations_are_squeezed_by_a_vanishing_amplitude() {
    let (x, _) = variable();
    for head in ["sin", "cos"] {
        let source = ratio(Expr::apply(head, [x.clone()]), x.clone());
        for target in [LimitTarget::PositiveInfinity, LimitTarget::NegativeInfinity] {
            assert_general_finite(eval_general(&source, target, LimitLimits::default()), 0, 1);
        }
    }
}

#[test]
fn normalized_gamma_ratio_uses_the_stirling_leading_term() {
    let (x, _) = variable();
    let half = BigRational::new(1.into(), 2.into());
    let gamma = crate::math::special::gamma::gamma;
    let numerator = gamma(&(&x + Expr::from_normalized_rational(half.clone()))).unwrap();
    let denominator = gamma(&x).unwrap() * Expr::pow_rational(x, half).unwrap();
    assert_general_finite(
        eval_general(
            &ratio(numerator, denominator),
            LimitTarget::PositiveInfinity,
            LimitLimits::default(),
        ),
        1,
        1,
    );
}

#[test]
fn erf_quotient_has_its_exact_linear_coefficient() {
    let (x, _) = variable();
    let expression = ratio(crate::math::special::erf::erf(x.clone()), x);
    let expected = Expr::integer(2)
        * Expr::pow_rational(
            Expr::exact_constant(crate::ExactConstant::Pi),
            BigRational::new((-1).into(), 2.into()),
        )
        .unwrap();
    let result = eval_general(
        &expression,
        rational_target(0, 1, LimitDirection::Both),
        LimitLimits::default(),
    );
    let GeneralLimitOutcome::Certified(result) = result else {
        panic!("expected a certified limit: {result:?}");
    };
    let LimitValue::Finite(actual) = result.value else {
        panic!("expected a finite limit");
    };
    assert_eq!(actual.without_conditions(), expected.without_conditions());
}

#[test]
fn logarithmic_limit_at_zero_respects_the_requested_side() {
    let (x, _) = variable();
    let expression = &x * Expr::apply("log", [x.clone()]);
    assert_general_finite(
        eval_general(
            &expression,
            rational_target(0, 1, LimitDirection::Right),
            LimitLimits::default(),
        ),
        0,
        1,
    );
    assert!(matches!(
        eval_general(
            &expression,
            rational_target(0, 1, LimitDirection::Left),
            LimitLimits::default()
        ),
        GeneralLimitOutcome::NoApproach(_)
    ));
}

#[test]
fn absolute_value_quotient_resolves_one_sided_limits_and_rejects_two_sided() {
    let (x, var) = variable();
    let expression = ratio(Expr::apply("Abs", [x.clone()]), x);
    assert_general_finite(
        eval_general(
            &expression,
            rational_target(0, 1, LimitDirection::Right),
            LimitLimits::default(),
        ),
        1,
        1,
    );
    assert_general_finite(
        eval_general(
            &expression,
            rational_target(0, 1, LimitDirection::Left),
            LimitLimits::default(),
        ),
        -1,
        1,
    );
    assert!(matches!(
        limit_at(
            &expression,
            &var,
            rational_target(0, 1, LimitDirection::Both),
            LimitLimits::default(),
        ),
        Err(LimitError::TwoSidedMismatch { .. })
    ));
}

#[test]
fn bounded_monotone_transcendentals_resolve_at_both_infinities() {
    let (x, _) = variable();
    let half_pi = Expr::mul([
        Expr::from_normalized_rational(BigRational::new(1.into(), 2.into())),
        Expr::exact_constant(crate::ExactConstant::Pi),
    ]);
    for head in ["atan", "ArcTan", "SinIntegral"] {
        let expr = Expr::apply(head, [x.clone()]);
        let pos = eval_general(&expr, LimitTarget::PositiveInfinity, LimitLimits::default());
        let GeneralLimitOutcome::Certified(pos) = pos else {
            panic!("expected certified +oo limit for {head}: {pos:?}");
        };
        assert_eq!(pos.value, LimitValue::Finite(half_pi.clone()));
        let neg = eval_general(&expr, LimitTarget::NegativeInfinity, LimitLimits::default());
        let GeneralLimitOutcome::Certified(neg) = neg else {
            panic!("expected certified -oo limit for {head}: {neg:?}");
        };
        assert_eq!(
            neg.value,
            LimitValue::Finite(Expr::mul([Expr::integer(-1), half_pi.clone()]))
        );
    }
    for head in ["tanh", "erf"] {
        let expr = Expr::apply(head, [x.clone()]);
        assert_general_finite(
            eval_general(&expr, LimitTarget::PositiveInfinity, LimitLimits::default()),
            1,
            1,
        );
        assert_general_finite(
            eval_general(&expr, LimitTarget::NegativeInfinity, LimitLimits::default()),
            -1,
            1,
        );
    }
}

#[test]
fn gruntz_nested_cancellations_and_iterated_logs() {
    let (x, _) = variable();
    let exp = |u| Expr::apply("exp", [u]);
    let log = |u| Expr::apply("log", [u]);
    let inv = power(x.clone(), -1);
    let tiny = exp(-&x);
    let nested = log(log(&x * exp(&x * exp(x.clone())) + Expr::integer(1)))
        - exp(exp(log(log(x.clone())) + &inv));
    let subpower = exp(Expr::apply("sqrt", [log(x.clone())]));
    let cases = [
        (nested, 0),
        (exp(&inv + &tiny) - exp(inv), 0),
        (ratio(power(log(x.clone()), 32), subpower.clone()), 0),
        (ratio(subpower, x.clone()), 0),
        (ratio(exp(log(log(log(x.clone())))), log(log(x.clone()))), 1),
        (
            ratio(
                exp(exp(x.clone()) + &x),
                exp(exp(x.clone())) * exp(x.clone()),
            ),
            1,
        ),
        (
            exp(exp(x.clone())) * (exp(exp(-exp(x.clone()))) - Expr::integer(1)),
            1,
        ),
    ];
    for (expression, expected) in cases {
        assert_general_finite(
            eval_general(
                &expression,
                LimitTarget::PositiveInfinity,
                LimitLimits::default(),
            ),
            expected,
            1,
        );
    }
}

#[test]
fn gruntz_stirling_and_factorial_tails() {
    let (x, _) = variable();
    let exp = |u| Expr::apply("exp", [u]);
    let pi = Expr::exact_constant(crate::ExactConstant::Pi);
    let sqrt = |u| Expr::pow_rational(u, BigRational::new(1.into(), 2.into())).unwrap();
    let stirling = (&x - Expr::from_normalized_rational(BigRational::new(1.into(), 2.into())))
        * Expr::apply("log", [x.clone()])
        - &x;
    let constant = sqrt(Expr::integer(2) * &pi);
    let log_gamma = Expr::apply("ln_gamma", [x.clone()]);
    let gamma = Expr::apply("gamma", [x.clone()]);
    let ei = Expr::apply("Ei", [x.clone()]);
    let erf = Expr::apply("erf", [x.clone()]);
    let cases = [
        (
            &x * (log_gamma - &stirling - Expr::apply("log", [constant.clone()])),
            1,
            12,
        ),
        (
            &x * (ratio(gamma, constant * exp(stirling)) - Expr::integer(1)),
            1,
            12,
        ),
        (&x * (ei * &x * exp(-&x) - Expr::integer(1)), 1, 1),
        (
            sqrt(pi) * &x * exp(power(x.clone(), 2)) * (Expr::integer(1) - erf),
            1,
            1,
        ),
    ];
    for (expression, n, d) in cases {
        let result = eval_general(
            &expression,
            LimitTarget::PositiveInfinity,
            LimitLimits::default().with_max_taylor_order(8),
        );
        let GeneralLimitOutcome::Certified(ref certified) = result else {
            panic!("{expression}: {result:?}")
        };
        let LimitValue::Finite(ref value) = certified.value else {
            panic!("{expression}: {result:?}")
        };
        assert_eq!(
            value.as_rational(),
            Some(&BigRational::new(n.into(), d.into())),
            "{expression}: {value}"
        );
    }
}

#[test]
fn gruntz_refines_analytic_tails_and_preserves_fixed_angles() {
    let (x, _) = variable();
    let theta = Expr::symbol("theta");
    let sine = |z| Expr::apply("sin", [z]);
    let displacement = power(x.clone(), -1);
    let quotient = &x * (sine(&theta + displacement) - sine(theta.clone()));
    assert_general_value(
        eval_general(
            &quotient,
            LimitTarget::PositiveInfinity,
            LimitLimits::default(),
        ),
        LimitValue::Finite(Expr::apply("cos", [theta])),
    );
    let half_pi = Expr::rational(1, 2).unwrap() * Expr::exact_constant(crate::ExactConstant::Pi);
    let atan_tail = &x * (half_pi - Expr::apply("atan", [x.clone()]));
    let tanh_tail = Expr::apply("exp", [Expr::integer(2) * &x])
        * (Expr::integer(1) - Expr::apply("tanh", [x.clone()]));
    for (expression, n) in [(atan_tail, 1), (tanh_tail, 2)] {
        assert_general_finite(
            eval_general(
                &expression,
                LimitTarget::PositiveInfinity,
                LimitLimits::default().with_max_taylor_order(8),
            ),
            n,
            1,
        );
    }
    let reciprocal = power(sine(x), -1);
    let outcome = eval_general(
        &reciprocal,
        LimitTarget::PositiveInfinity,
        LimitLimits::default(),
    );
    assert!(matches!(
        outcome,
        GeneralLimitOutcome::Unknown | GeneralLimitOutcome::Unsupported
    ));
}

#[test]
fn gruntz_tower_and_logarithm_comparison_battery() {
    let (x, _) = variable();
    let exp = |u| Expr::apply("exp", [u]);
    let log = |u| Expr::apply("log", [u]);
    let inv = power(x.clone(), -1);
    let tower = exp(exp(&x + &inv));
    let growth = assert_general_value(
        eval_general(
            &tower,
            LimitTarget::PositiveInfinity,
            LimitLimits::default(),
        ),
        LimitValue::Infinite(LimitSign::Positive),
    );
    assert!(matches!(
        growth.evidence,
        LimitCertificateEvidence::ExponentialGrowth { .. }
    ));
    let normalized = ratio(exp(exp(&x + exp(-&x))), exp(exp(x.clone())));
    assert_general_value(
        eval_general(
            &normalized,
            LimitTarget::PositiveInfinity,
            LimitLimits::default(),
        ),
        LimitValue::Finite(exp(Expr::integer(1))),
    );
    let cases = [
        (ratio(log(exp(x.clone()) + &x) - &x, &x * exp(-&x)), 1),
        (log(log(exp(exp(x.clone())) + &x)) - &x, 0),
        (ratio(exp(exp(&x - &inv)), exp(exp(x.clone()))), 0),
        (
            ratio(log(log(&x + Expr::integer(1))), log(log(x.clone()))),
            1,
        ),
        (ratio(log(Expr::integer(1) + exp(-&x)), exp(-&x)), 1),
    ];
    for (expression, n) in cases {
        assert_general_finite(
            eval_general(
                &expression,
                LimitTarget::PositiveInfinity,
                LimitLimits::default().with_max_taylor_order(8),
            ),
            n,
            1,
        );
    }
}
