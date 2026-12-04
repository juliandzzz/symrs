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

    let unsupported_composition = Expr::add([Expr::apply("exp", [x.clone()]), Expr::integer(1)]);
    assert_eq!(
        eval_general(
            &unsupported_composition,
            rational_target(1, 1, LimitDirection::Both),
            LimitLimits::default(),
        ),
        GeneralLimitOutcome::Unsupported
    );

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

    let unsupported = Expr::apply("cos", [power(x.clone(), -1)]);
    assert_eq!(
        eval_general(
            &unsupported,
            rational_target(0, 1, LimitDirection::Right),
            LimitLimits::default(),
        ),
        GeneralLimitOutcome::Unsupported
    );

    let high_order = ratio(power(x.clone(), 5), power(x.clone(), 4));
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
    assert_eq!(
        eval_general(
            &many_conditions,
            rational_target(0, 1, LimitDirection::Right),
            LimitLimits::default(),
        ),
        GeneralLimitOutcome::ResourceLimit
    );
}
