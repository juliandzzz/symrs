use super::*;

#[test]
fn general_limits_cover_rational_points_exp_log_and_both_infinities() {
    let (x, _) = variable();
    let x_minus_two = Expr::add([x.clone(), Expr::integer(-2)]);
    let removable = ratio(
        Expr::add([power(x.clone(), 2), Expr::integer(-4)]),
        x_minus_two.clone(),
    );
    let removable_certificate = assert_general_finite(
        eval_general(
            &removable,
            rational_target(2, 1, LimitDirection::Both),
            LimitLimits::default(),
        ),
        4,
        1,
    );
    assert_eq!(
        removable_certificate.coordinate_change,
        LimitCoordinateChange::RationalShift {
            point: BigRational::from_integer(BigInt::from(2)),
        }
    );
    let LimitCertificateEvidence::TwoSidedAgreement { left, right } =
        removable_certificate.evidence
    else {
        panic!("removable quotient should carry a two-sided agreement certificate");
    };
    for certificate in [left, right] {
        let LimitCertificateEvidence::DominantTermComparison {
            numerator,
            denominator,
            ..
        } = certificate.evidence
        else {
            panic!("one-sided proof should compare exact leading terms");
        };
        assert_eq!(
            numerator,
            LimitLeadingTerm::Nonzero {
                order: 1,
                coefficient: BigRational::from_integer(BigInt::from(4)),
                expanded_through: 1,
            }
        );
        assert_eq!(
            denominator,
            LimitLeadingTerm::Nonzero {
                order: 1,
                coefficient: BigRational::from_integer(BigInt::from(1)),
                expanded_through: 1,
            }
        );
    }

    let exponential = ratio(
        Expr::add([Expr::apply("exp", [x_minus_two.clone()]), Expr::integer(-1)]),
        x_minus_two.clone(),
    );
    assert_general_finite(
        eval_general(
            &exponential,
            rational_target(2, 1, LimitDirection::Both),
            LimitLimits::default(),
        ),
        1,
        1,
    );

    let square_root = crate::math::real_power(
        Expr::add([Expr::integer(1), x.clone()]),
        Expr::rational(1, 2).expect("nonzero denominator"),
    );
    let real_power_quotient = ratio(Expr::add([square_root, Expr::integer(-1)]), x.clone());
    assert_general_finite(
        eval_general(
            &real_power_quotient,
            rational_target(0, 1, LimitDirection::Both),
            LimitLimits::default(),
        ),
        1,
        2,
    );

    let logarithm = ratio(
        Expr::apply("log", [Expr::add([Expr::integer(1), x_minus_two.clone()])]),
        x_minus_two,
    );
    assert_general_finite(
        eval_general(
            &logarithm,
            rational_target(2, 1, LimitDirection::Both),
            LimitLimits::default(),
        ),
        1,
        1,
    );

    let half = BigRational::new(BigInt::from(1), BigInt::from(2));
    let half_expr = Expr::rational(1, 2).expect("nonzero rational denominator");
    let x_minus_half = Expr::add([x.clone(), Expr::mul([Expr::integer(-1), half_expr])]);
    let half_exponential = Expr::add([
        Expr::apply("exp", [x_minus_half.clone()]),
        Expr::integer(-1),
    ]);
    let half_removable = ratio(half_exponential, x_minus_half);
    assert_general_finite(
        eval_general(
            &half_removable,
            LimitTarget::AtRational {
                point: half,
                direction: LimitDirection::Both,
            },
            LimitLimits::default(),
        ),
        1,
        1,
    );

    let x_squared = power(x.clone(), 2);
    let rational = ratio(
        Expr::add([
            Expr::mul([Expr::integer(3), x_squared.clone()]),
            Expr::integer(1),
        ]),
        Expr::add([x_squared, Expr::integer(5)]),
    );
    for target in [LimitTarget::PositiveInfinity, LimitTarget::NegativeInfinity] {
        assert_general_finite(
            eval_general(&rational, target, LimitLimits::default()),
            3,
            1,
        );
    }
    let positive_infinity = assert_general_value(
        eval_general(&x, LimitTarget::PositiveInfinity, LimitLimits::default()),
        LimitValue::Infinite(LimitSign::Positive),
    );
    assert_eq!(
        positive_infinity.coordinate_change,
        LimitCoordinateChange::ReciprocalAtInfinity {
            direction: LimitSign::Positive,
        }
    );
    assert_general_value(
        eval_general(&x, LimitTarget::NegativeInfinity, LimitLimits::default()),
        LimitValue::Infinite(LimitSign::Negative),
    );
    assert_general_finite(
        eval_general(
            &power(x, -1),
            LimitTarget::PositiveInfinity,
            LimitLimits::default(),
        ),
        0,
        1,
    );
}

#[test]
fn regular_radical_quotient_has_an_exact_limit() {
    let (eps, variable) = variable();
    let base = Expr::add([Expr::integer(1), Expr::mul([Expr::integer(4), eps.clone()])]);
    let root = Expr::pow_rational(base.clone(), BigRational::new(1.into(), 2.into()))
        .expect("symbolic square root is defined under its domain guards");
    let expression = ratio(
        Expr::mul([
            base,
            root.clone(),
            Expr::add([Expr::integer(2), -eps.clone()]),
        ]),
        Expr::mul([Expr::integer(16), Expr::add([root, Expr::integer(1), eps])]),
    );

    let series = crate::math::laurent_series(&expression, &variable, 1)
        .expect("the expression has a rational Laurent expansion");
    assert_eq!(
        series.coefficient(0),
        Some(BigRational::new(1.into(), 16.into()))
    );
    let certificate = assert_general_finite(
        eval_general(
            &expression,
            rational_target(0, 1, LimitDirection::Both),
            LimitLimits::default(),
        ),
        1,
        16,
    );
    let LimitCertificateEvidence::CompositionContinuityAtRationalPoint {
        checked_domain_conditions,
        ..
    } = certificate.evidence
    else {
        panic!("the radical quotient should have a continuity certificate");
    };
    assert_eq!(checked_domain_conditions, expression.domain_conditions());
}

#[test]
fn continuity_composes_real_heads_and_checks_symbolic_denominators() {
    let (x, _) = variable();
    let one = Expr::integer(1);
    let half = Expr::rational(1, 2).unwrap();
    let shifted = Expr::add([x.clone(), half.clone()]);
    let composition = |argument: Expr| {
        let circular = Expr::apply("sin", [Expr::apply("cos", [argument.clone()])]);
        let positive = Expr::add([one.clone(), Expr::apply("exp", [argument])]);
        Expr::add([circular, Expr::apply("log", [positive])])
    };
    let denominator = |argument| -Expr::add([one.clone(), Expr::apply("exp", [argument])]);
    let expression = ratio(composition(shifted), denominator(x));
    let certificate = assert_general_value(
        eval_general(
            &expression,
            rational_target(1, 2, LimitDirection::Left),
            LimitLimits::default(),
        ),
        LimitValue::Finite(ratio(composition(one.clone()), denominator(half)).without_conditions()),
    );
    let LimitCertificateEvidence::CompositionContinuityAtRationalPoint {
        checked_domain_conditions,
        ..
    } = certificate.evidence
    else {
        panic!("the nested composition should carry a continuity certificate");
    };
    for condition in expression.domain_conditions() {
        assert!(checked_domain_conditions.contains(condition));
    }
    assert!(checked_domain_conditions.iter().any(|condition| {
        matches!(condition, DomainCondition::Predicate { name, .. }
            if name.as_ref() == crate::math::REAL_POSITIVE_DOMAIN_PREDICATE)
    }));
}

#[test]
fn continuity_does_not_discharge_a_guard_holding_only_at_the_target() {
    let (x, _) = variable();
    let dx = Expr::add([x.clone(), Expr::integer(-1)]);
    let guarded = Expr::apply("exp", [x]).with_domain_condition(DomainCondition::predicate(
        crate::math::RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE,
        [-power(dx, 2)],
    ));
    assert!(matches!(
        eval_general(
            &guarded,
            rational_target(1, 1, LimitDirection::Both),
            LimitLimits::default(),
        ),
        GeneralLimitOutcome::NoApproach(_)
    ));
}

#[test]
fn direct_continuity_certificates_are_domain_checked_and_non_overlapping() {
    let (x, _) = variable();
    let exponential = Expr::apply("exp", [x.clone()]);
    let exp_certificate = match eval_general(
        &exponential,
        rational_target(1, 1, LimitDirection::Both),
        LimitLimits::default(),
    ) {
        GeneralLimitOutcome::Certified(CertifiedLimit {
            value: LimitValue::Finite(value),
            certificate,
        }) => {
            assert_eq!(value, Expr::apply("exp", [Expr::integer(1)]));
            certificate
        }
        outcome => panic!("expected exp continuity certificate, received {outcome:?}"),
    };
    assert!(matches!(
        exp_certificate.evidence,
        LimitCertificateEvidence::ContinuityAtRationalPoint {
            head: RationalContinuityHead::Exponential,
            argument,
            domain_check: RationalContinuityDomainCheck::ExponentialArgumentIsReal { value },
        } if argument == x && value == BigRational::from_integer(BigInt::from(1))
    ));

    let logarithm = Expr::apply("log", [x.clone()]);
    let log_certificate = match eval_general(
        &logarithm,
        rational_target(2, 1, LimitDirection::Both),
        LimitLimits::default(),
    ) {
        GeneralLimitOutcome::Certified(CertifiedLimit {
            value: LimitValue::Finite(value),
            certificate,
        }) => {
            assert_eq!(value, Expr::apply("log", [Expr::integer(2)]));
            certificate
        }
        outcome => panic!("expected log continuity certificate, received {outcome:?}"),
    };
    assert!(matches!(
        log_certificate.evidence,
        LimitCertificateEvidence::ContinuityAtRationalPoint {
            head: RationalContinuityHead::NaturalLogarithm,
            argument,
            domain_check: RationalContinuityDomainCheck::LogarithmArgumentIsStrictlyPositive { value },
        } if argument == x && value == BigRational::from_integer(BigInt::from(2))
    ));

    let logarithm_constant = Expr::apply("log", [Expr::integer(2)]);
    let constant_log_certificate = match eval_general(
        &logarithm_constant,
        rational_target(0, 1, LimitDirection::Left),
        LimitLimits::default(),
    ) {
        GeneralLimitOutcome::Certified(CertifiedLimit {
            value: LimitValue::Finite(value),
            certificate,
        }) => {
            assert_eq!(value, logarithm_constant);
            certificate
        }
        outcome => {
            panic!("expected positive rational-log continuity certificate, received {outcome:?}")
        }
    };
    assert!(matches!(
        constant_log_certificate.evidence,
        LimitCertificateEvidence::ContinuityAtRationalPoint {
            head: RationalContinuityHead::NaturalLogarithm,
            argument,
            domain_check: RationalContinuityDomainCheck::LogarithmArgumentIsStrictlyPositive { value },
        } if argument.as_rational() == Some(&BigRational::from_integer(BigInt::from(2)))
            && value == BigRational::from_integer(BigInt::from(2))
    ));

    let exponential_constant =
        Expr::apply("exp", [Expr::rational(3, 2).expect("nonzero denominator")]);
    let constant_certificate = match eval_general(
        &exponential_constant,
        rational_target(0, 1, LimitDirection::Right),
        LimitLimits::default(),
    ) {
        GeneralLimitOutcome::Certified(CertifiedLimit {
            value: LimitValue::Finite(value),
            certificate,
        }) => {
            assert_eq!(value, exponential_constant);
            certificate
        }
        outcome => {
            panic!("expected rational-argument continuity certificate, received {outcome:?}")
        }
    };
    assert!(matches!(
        constant_certificate.evidence,
        LimitCertificateEvidence::ContinuityAtRationalPoint {
            head: RationalContinuityHead::Exponential,
            argument,
            domain_check: RationalContinuityDomainCheck::ExponentialArgumentIsReal { value },
        } if argument.as_rational() == Some(&BigRational::new(BigInt::from(3), BigInt::from(2)))
            && value == BigRational::new(BigInt::from(3), BigInt::from(2))
    ));

    for point in [-1, 0] {
        let refused = eval_general(
            &logarithm,
            rational_target(point, 1, LimitDirection::Both),
            LimitLimits::default(),
        );
        assert!(
            !matches!(
                refused,
                GeneralLimitOutcome::Certified(CertifiedLimit {
                    value: LimitValue::Finite(_),
                    ..
                })
            ),
            "log at a nonpositive argument must not receive a finite value"
        );

        let logarithm_of_boundary = Expr::apply("log", [Expr::integer(point)]);
        let refused = eval_general(
            &logarithm_of_boundary,
            rational_target(2, 1, LimitDirection::Both),
            LimitLimits::default(),
        );
        assert!(
            !matches!(
                refused,
                GeneralLimitOutcome::Certified(CertifiedLimit {
                    value: LimitValue::Finite(_),
                    ..
                })
            ),
            "log of a nonpositive rational must not be returned as a finite value"
        );
    }

    let composition = Expr::add([exponential.clone(), Expr::integer(1)]);
    let certificate = assert_general_value(
        eval_general(
            &composition,
            rational_target(1, 1, LimitDirection::Both),
            LimitLimits::default(),
        ),
        LimitValue::Finite(Expr::add([
            Expr::apply("exp", [Expr::integer(1)]),
            Expr::integer(1),
        ])),
    );
    assert!(matches!(
        certificate.evidence,
        LimitCertificateEvidence::CompositionContinuityAtRationalPoint {
            expression, checked_domain_conditions, ..
        } if expression == composition && checked_domain_conditions.is_empty()
    ));

    let guarded_exponential =
        exponential
            .clone()
            .with_domain_condition(DomainCondition::predicate(
                "tests::opaque_continuity_guard",
                [x.clone()],
            ));
    assert_eq!(
        eval_general(
            &guarded_exponential,
            rational_target(1, 1, LimitDirection::Both),
            LimitLimits::default(),
        ),
        GeneralLimitOutcome::Unknown
    );

    let m13_supported = match eval_general(
        &exponential,
        rational_target(0, 1, LimitDirection::Both),
        LimitLimits::default(),
    ) {
        GeneralLimitOutcome::Certified(CertifiedLimit {
            value: LimitValue::Finite(value),
            certificate,
        }) => {
            assert_eq!(value, Expr::integer(1));
            certificate
        }
        outcome => panic!("M13 should decide exp(x) at zero, received {outcome:?}"),
    };
    assert!(matches!(
        m13_supported.evidence,
        LimitCertificateEvidence::TwoSidedAgreement { left, right }
            if matches!(left.evidence, LimitCertificateEvidence::DominantTermComparison { .. })
                && matches!(right.evidence, LimitCertificateEvidence::DominantTermComparison { .. })
    ));
}

#[test]
fn general_limits_classify_poles_oscillation_and_nonexistent_approaches() {
    let (x, _) = variable();
    let pole = ratio(Expr::integer(1), Expr::add([x.clone(), Expr::integer(-3)]));
    assert_general_value(
        eval_general(
            &pole,
            rational_target(3, 1, LimitDirection::Right),
            LimitLimits::default(),
        ),
        LimitValue::Infinite(LimitSign::Positive),
    );
    assert_general_value(
        eval_general(
            &pole,
            rational_target(3, 1, LimitDirection::Left),
            LimitLimits::default(),
        ),
        LimitValue::Infinite(LimitSign::Negative),
    );
    let mismatch = try_eval_general(
        &power(x.clone(), -1),
        rational_target(0, 1, LimitDirection::Both),
        LimitLimits::default(),
    )
    .expect_err("opposite reciprocal sides must not be collapsed to divergence");
    let LimitError::TwoSidedMismatch { left, right } = mismatch else {
        panic!("expected a typed two-sided mismatch, received {mismatch:?}");
    };
    assert_eq!(left.value, LimitValue::Infinite(LimitSign::Negative));
    assert_eq!(right.value, LimitValue::Infinite(LimitSign::Positive));
    assert!(matches!(
        left.certificate.evidence,
        LimitCertificateEvidence::DominantTermComparison { .. }
    ));
    assert!(matches!(
        right.certificate.evidence,
        LimitCertificateEvidence::DominantTermComparison { .. }
    ));

    let oscillatory = Expr::apply("sin", [power(x.clone(), -1)]);
    let oscillatory_certificate = assert_general_value(
        eval_general(
            &oscillatory,
            rational_target(0, 1, LimitDirection::Both),
            LimitLimits::default(),
        ),
        LimitValue::Divergent,
    );
    assert!(matches!(
        oscillatory_certificate.evidence,
        LimitCertificateEvidence::TwoSidedNonLimit { .. }
    ));
    let one_sided_oscillation = assert_general_value(
        eval_general(
            &oscillatory,
            rational_target(0, 1, LimitDirection::Right),
            LimitLimits::default(),
        ),
        LimitValue::Divergent,
    );
    assert!(matches!(
        one_sided_oscillation.evidence,
        LimitCertificateEvidence::OscillatoryLaurentPole {
            leading_order: -1,
            ..
        }
    ));

    let nowhere_defined =
        Expr::integer(5).with_domain_condition(DomainCondition::NonZero(Expr::integer(0)));
    assert!(matches!(
        eval_general(
            &nowhere_defined,
            rational_target(0, 1, LimitDirection::Both),
            LimitLimits::default(),
        ),
        GeneralLimitOutcome::NoApproach(LimitCertificate {
            evidence: LimitCertificateEvidence::TwoSidedNoApproach { .. },
            ..
        })
    ));
}

#[test]
fn general_limits_preserve_domain_unknown_unsupported_and_resource_outcomes() {
    let (x, _) = variable();
    let positive = Expr::integer(2).with_domain_condition(DomainCondition::predicate(
        crate::math::REAL_POSITIVE_DOMAIN_PREDICATE,
        [x.clone()],
    ));
    assert_general_finite(
        eval_general(
            &positive,
            rational_target(0, 1, LimitDirection::Right),
            LimitLimits::default(),
        ),
        2,
        1,
    );
    assert!(matches!(
        eval_general(
            &positive,
            rational_target(0, 1, LimitDirection::Left),
            LimitLimits::default(),
        ),
        GeneralLimitOutcome::NoApproach(LimitCertificate {
            evidence: LimitCertificateEvidence::NoApproach { .. },
            ..
        })
    ));

    let opaque = Expr::integer(1).with_domain_condition(DomainCondition::predicate(
        "tests::opaque_general_limit_condition",
        [x.clone()],
    ));
    assert_eq!(
        eval_general(
            &opaque,
            rational_target(0, 1, LimitDirection::Right),
            LimitLimits::default(),
        ),
        GeneralLimitOutcome::Unknown
    );

    let unsupported = Expr::apply("tests::opaque", [power(x.clone(), -1)]);
    assert_eq!(
        eval_general(
            &unsupported,
            rational_target(0, 1, LimitDirection::Right),
            LimitLimits::default(),
        ),
        GeneralLimitOutcome::Unsupported
    );

    let high_order = ratio(
        power(Expr::apply("sin", [x.clone()]), 5),
        power(x.clone(), 4),
    );
    assert_eq!(
        eval_general(
            &high_order,
            rational_target(0, 1, LimitDirection::Right),
            LimitLimits {
                max_taylor_order: 3,
                ..LimitLimits::default()
            },
        ),
        GeneralLimitOutcome::Unknown
    );
    assert_eq!(
        eval_general(
            &power(x.clone(), 5),
            rational_target(0, 1, LimitDirection::Right),
            LimitLimits {
                max_taylor_order: 3,
                ..LimitLimits::default()
            },
        ),
        GeneralLimitOutcome::Unknown
    );

    assert_eq!(
        eval_general(
            &Expr::add([x, Expr::integer(1)]),
            rational_target(0, 1, LimitDirection::Both),
            LimitLimits {
                max_taylor_order: 8,
                max_expression_nodes: 1,
            },
        ),
        GeneralLimitOutcome::ResourceLimit
    );

    let mut many_conditions = Expr::integer(1);
    for index in 0..=crate::math::MAX_DOMAIN_REASONING_CONDITIONS {
        many_conditions = many_conditions.with_domain_condition(DomainCondition::predicate(
            format!("tests::limit_condition_{index}"),
            std::iter::empty::<Expr>(),
        ));
    }
    let target = rational_target(0, 1, LimitDirection::Right);
    assert_eq!(
        eval_general(&many_conditions, target.clone(), LimitLimits::default()),
        GeneralLimitOutcome::Unknown
    );
    assert_eq!(
        eval_general(
            &many_conditions,
            target,
            LimitLimits::default().with_max_expression_nodes(64)
        ),
        GeneralLimitOutcome::ResourceLimit
    );
}

fn spike_fa(a: &Expr) -> Expr {
    let half = BigRational::new(1.into(), 2.into());
    let three_halves = BigRational::new(3.into(), 2.into());
    let sqrt3 = Expr::pow_rational(Expr::integer(3), half).unwrap();
    let quadratic = Expr::add([
        Expr::integer(1),
        a.clone(),
        Expr::pow(a.clone(), 2).unwrap(),
    ]);
    let denom_root = Expr::pow_rational(quadratic, three_halves).unwrap();
    Expr::mul([
        Expr::rational(3, 2).unwrap(),
        sqrt3,
        a.clone(),
        Expr::add([Expr::integer(1), a.clone()]),
        Expr::pow(denom_root, -1).unwrap(),
    ])
}

#[test]
fn smooth_radical_zero_over_zero_quotient_has_exact_limit() {
    let (a, _) = variable();
    let fa = spike_fa(&a);
    let one_minus_a = Expr::add([Expr::integer(1), -a.clone()]);
    let numerator = Expr::add([Expr::integer(1), -fa]);

    // Exact repro: limit((1 - fa) / (1 - a)^2, a, 1) == 3/8
    let quotient = ratio(numerator.clone(), power(one_minus_a.clone(), 2));
    let cert = assert_general_finite(
        eval_general(
            &quotient,
            rational_target(1, 1, LimitDirection::Both),
            LimitLimits::default(),
        ),
        3,
        8,
    );
    assert!(matches!(
        cert.evidence,
        LimitCertificateEvidence::TwoSidedAgreement { left, right }
            if matches!(left.evidence, LimitCertificateEvidence::SmoothQuotientComparison { .. })
                && matches!(right.evidence, LimitCertificateEvidence::SmoothQuotientComparison { .. })
    ));

    // Numerator vanishes to order 2, denominator to order 1 -> 0
    let vanishes = ratio(numerator.clone(), one_minus_a.clone());
    assert_general_finite(
        eval_general(
            &vanishes,
            rational_target(1, 1, LimitDirection::Both),
            LimitLimits::default(),
        ),
        0,
        1,
    );

    // Numerator vanishes to order 2, denominator to order 4 -> +oo on both sides
    let even_pole = ratio(numerator.clone(), power(one_minus_a.clone(), 4));
    assert_general_value(
        eval_general(
            &even_pole,
            rational_target(1, 1, LimitDirection::Both),
            LimitLimits::default(),
        ),
        LimitValue::Infinite(LimitSign::Positive),
    );

    // Numerator vanishes to order 2, denominator to order 3 -> -oo from right, +oo from left
    let odd_pole = ratio(numerator.clone(), power(one_minus_a, 3));
    assert_general_value(
        eval_general(
            &odd_pole,
            rational_target(1, 1, LimitDirection::Right),
            LimitLimits::default(),
        ),
        LimitValue::Infinite(LimitSign::Negative),
    );
    assert_general_value(
        eval_general(
            &odd_pole,
            rational_target(1, 1, LimitDirection::Left),
            LimitLimits::default(),
        ),
        LimitValue::Infinite(LimitSign::Positive),
    );
    assert!(matches!(
        limit_at(
            &odd_pole,
            &Symbol::new("x"),
            rational_target(1, 1, LimitDirection::Both),
            LimitLimits::default(),
        ),
        Err(LimitError::TwoSidedMismatch { .. })
    ));

    // Respects max_taylor_order budget
    assert_eq!(
        eval_general(
            &quotient,
            rational_target(1, 1, LimitDirection::Both),
            LimitLimits {
                max_taylor_order: 1,
                ..LimitLimits::default()
            },
        ),
        GeneralLimitOutcome::Unknown
    );

    // General smooth radical difference quotient: (sqrt(2 + x) - sqrt(2)) / x at 0 == 2^(-3/2)
    let half = BigRational::new(1.into(), 2.into());
    let sqrt2 = Expr::pow_rational(Expr::integer(2), half.clone()).unwrap();
    let diff_quot = ratio(
        Expr::add([
            Expr::pow_rational(Expr::add([Expr::integer(2), a.clone()]), half).unwrap(),
            -sqrt2.clone(),
        ]),
        a.clone(),
    );
    let expected_slope = Expr::mul([Expr::rational(1, 4).unwrap(), sqrt2.clone()]);
    assert_general_value(
        eval_general(
            &diff_quot,
            rational_target(0, 1, LimitDirection::Both),
            LimitLimits::default(),
        ),
        LimitValue::Finite(expected_slope),
    );

    // Non-interior / exterior domain guards remain strictly rejected
    let bad_root = ratio(
        Expr::pow_rational(
            Expr::add([Expr::integer(-1), a.clone()]),
            BigRational::new(1.into(), 2.into()),
        )
        .unwrap(),
        a.clone(),
    );
    assert!(matches!(
        eval_general(
            &bad_root,
            rational_target(0, 1, LimitDirection::Both),
            LimitLimits::default()
        ),
        GeneralLimitOutcome::NoApproach(_)
    ));

    let opaque_guarded = quotient.with_domain_condition(DomainCondition::predicate(
        "tests::opaque_smooth_guard",
        [a.clone()],
    ));
    assert_eq!(
        eval_general(
            &opaque_guarded,
            rational_target(1, 1, LimitDirection::Both),
            LimitLimits::default()
        ),
        GeneralLimitOutcome::Unknown
    );

    // 1 / (1 - fa) at a = 1 has order 0 / order 2 with positive leading coefficients -> +oo
    let inv_gap = Expr::pow(numerator, -1).unwrap();
    assert_general_value(
        eval_general(
            &inv_gap,
            rational_target(1, 1, LimitDirection::Both),
            LimitLimits::default(),
        ),
        LimitValue::Infinite(LimitSign::Positive),
    );

    // Irrational finite target: (x^2 - 2) / (x - sqrt(2)) as x -> sqrt(2) == 2*sqrt(2)
    let irrational_quot = ratio(
        Expr::add([power(a.clone(), 2), Expr::integer(-2)]),
        Expr::add([a.clone(), -sqrt2.clone()]),
    );
    assert_general_value(
        eval_general(
            &irrational_quot,
            LimitTarget::AtExpression {
                point: sqrt2.clone(),
                direction: LimitDirection::Both,
            },
            LimitLimits::default(),
        ),
        LimitValue::Finite(Expr::mul([Expr::integer(2), sqrt2])),
    );

    // Boundary square root: sqrt(x) has no left-hand approach at x = 0
    let boundary_root =
        Expr::pow_rational(a.clone(), BigRational::new(1.into(), 2.into())).unwrap();
    assert!(matches!(
        eval_general(
            &boundary_root,
            rational_target(0, 1, LimitDirection::Left),
            LimitLimits::default()
        ),
        GeneralLimitOutcome::NoApproach(_)
    ));
    assert!(matches!(
        eval_general(
            &boundary_root,
            rational_target(0, 1, LimitDirection::Both),
            LimitLimits::default()
        ),
        GeneralLimitOutcome::NoApproach(_)
    ));
}
