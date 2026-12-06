use super::*;
use symrs_core::expand;

#[test]
fn master_classifies_subcritical_critical_and_supercritical_tolls() {
    let x = Symbol::new("x");
    let limits = TcsLimits::default();
    for (q, expected_power, expected_log_power) in [
        (0, GrowthPower::Critical, 0),
        (1, GrowthPower::Critical, 1),
        (2, GrowthPower::Rational(rat(2, 1)), 0),
    ] {
        let toll = monomial(&x, rat(q, 1), 0);
        let result = master_theorem(rat(2, 1), rat(2, 1), &toll, &x, &limits).unwrap();
        assert_eq!(
            result.critical_exponent(),
            &CriticalExponent::Rational(rat(1, 1))
        );
        assert_eq!(
            result.theta(),
            &ThetaBound {
                power: expected_power,
                log_factor: LogFactor::Power(rat(expected_log_power, 1))
            }
        );
    }
}

#[test]
fn critical_log_integrals_use_the_correct_endpoint() {
    let x = Symbol::new("x");
    let log_x = logarithm(&x);
    let limits = TcsLimits::default();
    for (k, log_factor, expected) in [
        (
            -2,
            LogFactor::Power(rat(0, 1)),
            Expr::add([
                Expr::from(1),
                Expr::mul([Expr::from(-1), Expr::pow(log_x.clone(), -1).unwrap()]),
            ]),
        ),
        (-1, LogFactor::LogLog, Expr::apply("log", [log_x.clone()])),
        (
            2,
            LogFactor::Power(rat(3, 1)),
            Expr::mul([Expr::from(rat(1, 3)), Expr::pow(log_x, 3).unwrap()]),
        ),
    ] {
        let toll = monomial(&x, rat(1, 1), k);
        let result = master_theorem(rat(2, 1), rat(2, 1), &toll, &x, &limits).unwrap();
        assert_eq!(result.theta().log_factor, log_factor);
        let actual = result
            .akra_bazzi_integral(&x, &Symbol::new("p"), &limits)
            .unwrap();
        assert_eq!(expand(&actual).unwrap(), expand(&expected).unwrap());
    }
}

#[test]
fn full_akra_bazzi_expression_includes_the_homogeneous_term() {
    let x = Symbol::new("x");
    let p = Symbol::new("p");
    let limits = TcsLimits::default();
    let toll = Expr::from(&x);
    let result = master_theorem(rat(2, 1), rat(2, 1), &toll, &x, &limits).unwrap();
    assert_eq!(
        result.akra_bazzi_integral(&x, &p, &limits).unwrap(),
        logarithm(&x)
    );
    assert_eq!(
        result.akra_bazzi_expression(&x, &p, &limits).unwrap(),
        Expr::mul([Expr::from(&x), Expr::add([Expr::from(1), logarithm(&x)])]),
    );

    let result = master_theorem(rat(1, 1), rat(2, 1), &toll, &x, &limits).unwrap();
    assert_eq!(
        result.akra_bazzi_integral(&x, &p, &limits).unwrap(),
        Expr::add([Expr::apply("exp", [logarithm(&x)]), Expr::from(-1)]),
    );
}

#[test]
fn rational_roots_include_nondyadic_and_negative_exponents() {
    let x = Symbol::new("x");
    let limits = TcsLimits::default();
    // At p=1/3 the weighted terms are 1/2 and (3/2)*(1/3), respectively.
    let branches = [branch(rat(1, 1), rat(1, 8)), branch(rat(3, 2), rat(1, 27))];
    let result = akra_bazzi(&branches, &Expr::from(1), &x, &limits).unwrap();
    let expected = CriticalExponent::Rational(rat(1, 3));
    assert_eq!(result.critical_exponent(), &expected);
    assert!(expected.verify(&branches, &limits).unwrap());
    assert!(
        !CriticalExponent::Rational(rat(1, 2))
            .verify(&branches, &limits)
            .unwrap()
    );

    let result = master_theorem(rat(1, 2), rat(8, 1), &Expr::from(0), &x, &limits).unwrap();
    assert_eq!(
        result.critical_exponent(),
        &CriticalExponent::Rational(rat(-1, 3))
    );
    assert_eq!(result.theta().power, GrowthPower::Critical);
    assert_eq!(
        result
            .akra_bazzi_integral(&x, &Symbol::new("p"), &limits)
            .unwrap(),
        Expr::from(0)
    );
}

#[test]
fn isolated_root_refines_against_tolls_and_remains_symbolic() {
    let x = Symbol::new("x");
    let p = Symbol::new("p");
    let limits = TcsLimits::default();
    let branches = [branch(rat(1, 1), rat(1, 2)), branch(rat(1, 1), rat(1, 3))];
    let lower = rat(7, 9);
    let upper = rat(4, 5);
    // Independent sign witnesses: each pair of bounds sums to 1.
    assert!(rat(29, 50).pow(9) < rat(1, 2).pow(7));
    assert!(rat(21, 50).pow(9) < rat(1, 3).pow(7));
    assert!(rat(23, 40).pow(5) > rat(1, 2).pow(4));
    assert!(rat(17, 40).pow(5) > rat(1, 3).pow(4));

    let toll = Expr::add([
        monomial(&x, lower.clone(), 3),
        monomial(&x, upper.clone(), -2),
    ]);
    let result = akra_bazzi(&branches, &toll, &x, &limits).unwrap();
    let expected = CriticalExponent::Isolated {
        lower,
        upper: upper.clone(),
    };
    assert_eq!(result.critical_exponent(), &expected);
    assert!(expected.verify(&branches, &limits).unwrap());
    assert_eq!(
        result.theta(),
        &ThetaBound {
            power: GrowthPower::Rational(upper),
            log_factor: LogFactor::Power(rat(-2, 1))
        }
    );
    let integral = result.akra_bazzi_integral(&x, &p, &limits).unwrap();
    assert!(integral.contains_symbol(&p));
    assert!(integral.contains_symbol(&x));
    let exact_factor = Expr::apply("exp", [Expr::mul([Expr::from(&p), logarithm(&x)])]);
    assert_eq!(
        result.akra_bazzi_expression(&x, &p, &limits).unwrap(),
        Expr::mul([exact_factor, Expr::add([Expr::from(1), integral])]),
    );
    assert!(matches!(
        result.akra_bazzi_integral(&x, &x, &limits),
        Err(TcsError::InvalidInput(_))
    ));
}

#[test]
fn close_radical_comparison_refines_beyond_initial_dyadic_precision() {
    let limits = TcsLimits::default();
    let branches = [
        branch(rat(181, 256), rat(1, 2)),
        branch(rat(181, 256), rat(1, 2)),
    ];
    // F(0) = 181/128 > 1, and F(1/2) = 181/(128*sqrt(2)) < 1.
    assert!(rat(181, 128).pow(2) < rat(2, 1));
    // At 8 bits the upper enclosure of F(1/2) is still greater than 1.
    assert!(rat(181, 128) * rat(182, 256) > rat(1, 1));
    let certificate = CriticalExponent::Isolated {
        lower: rat(0, 1),
        upper: rat(1, 2),
    };
    assert!(certificate.verify(&branches, &limits).unwrap());
}

#[test]
fn false_interval_certificates_reject_endpoints_and_nonbracketing_pairs() {
    let limits = TcsLimits::default();
    // The true exponent is 1, so only open intervals containing 1 verify.
    let branches = [branch(rat(2, 1), rat(1, 2))];
    for (lower, upper) in [(0, 1), (1, 2), (2, 3), (2, 0), (1, 1)] {
        let claim = CriticalExponent::Isolated {
            lower: rat(lower, 1),
            upper: rat(upper, 1),
        };
        assert!(!claim.verify(&branches, &limits).unwrap());
    }
    assert!(
        CriticalExponent::Isolated {
            lower: rat(0, 1),
            upper: rat(2, 1)
        }
        .verify(&branches, &limits)
        .unwrap()
    );
}

#[test]
fn subleading_exact_toll_power_resolves_a_root_outside_the_rational_probe_range() {
    let x = Symbol::new("x");
    let limits = TcsLimits::default();
    let small = rat(1, 17);
    let branches = [
        branch(rat(1, 1), rat(1, 2).pow(17)),
        branch(rat(3, 2), rat(1, 3).pow(17)),
    ];
    let toll = Expr::add([Expr::from(&x), monomial(&x, small.clone(), -1)]);
    let result = akra_bazzi(&branches, &toll, &x, &limits).unwrap();
    assert_eq!(
        result.critical_exponent(),
        &CriticalExponent::Rational(small)
    );
    assert_eq!(
        result.theta(),
        &ThetaBound {
            power: GrowthPower::Rational(rat(1, 1)),
            log_factor: LogFactor::Power(rat(0, 1))
        }
    );
    let p = Symbol::new("p");
    let integral = result.akra_bazzi_integral(&x, &p, &limits).unwrap();
    assert!(!integral.contains_symbol(&p));
    assert!(
        integral
            .children()
            .iter()
            .any(|term| term == &Expr::apply("log", [logarithm(&x)]))
    );
}

#[test]
fn noncritical_closed_forms_integrate_positive_and_negative_log_powers() {
    let x = Symbol::new("x");
    let log_x = logarithm(&x);
    let limits = TcsLimits::default();
    let exp = |arg| Expr::apply("exp", [arg]);
    let ei = symrs::math::exp_integral_ei;
    // For p=1 and q=2, substituting t=log(x) yields exp(t)*(t+t^-2).
    // An antiderivative is exp(t)*(t-1-t^-1)+Ei(t). Subtract its value at t=1.
    let toll = Expr::add([monomial(&x, rat(2, 1), 1), monomial(&x, rat(2, 1), -2)]);
    let result = master_theorem(rat(2, 1), rat(2, 1), &toll, &x, &limits).unwrap();
    assert_eq!(
        result.theta(),
        &ThetaBound {
            power: GrowthPower::Rational(rat(2, 1)),
            log_factor: LogFactor::Power(rat(1, 1))
        }
    );
    let integral = result
        .akra_bazzi_integral(&x, &Symbol::new("p"), &limits)
        .unwrap();
    let expected = Expr::add([
        Expr::mul([
            exp(log_x.clone()),
            Expr::add([log_x.clone(), Expr::from(-1)]),
        ]),
        ei(log_x.clone()),
        Expr::mul([
            Expr::from(-1),
            exp(log_x.clone()),
            Expr::pow(log_x, -1).unwrap(),
        ]),
        Expr::mul([Expr::from(-1), ei(Expr::from(1))]),
        exp(Expr::from(1)),
    ]);
    assert_eq!(expand(&integral).unwrap(), expand(&expected).unwrap());
}

#[test]
fn unsupported_tolls_malformed_branches_and_budget_exhaustion_are_distinct() {
    let x = Symbol::new("x");
    let limits = TcsLimits::default();
    let branches = [branch(rat(2, 1), rat(1, 2))];
    let guarded =
        Expr::from(&x).with_domain_condition(symrs_core::DomainCondition::NonZero(Expr::from(0)));
    for toll in [Expr::apply("sin", [Expr::from(&x)]), guarded] {
        assert!(matches!(
            akra_bazzi(&branches, &toll, &x, &limits),
            Err(TcsError::Unsupported(_))
        ));
    }
    for bad in [
        branch(rat(0, 1), rat(1, 2)),
        branch(rat(1, 1), rat(1, 1)),
        branch(BigRational::new_raw(1.into(), 0.into()), rat(1, 2)),
    ] {
        assert!(matches!(
            akra_bazzi(&[bad], &Expr::from(1), &x, &limits),
            Err(TcsError::InvalidInput(_))
        ));
    }
    assert!(matches!(
        akra_bazzi(&branches, &Expr::from(-1), &x, &limits),
        Err(TcsError::InvalidInput(_))
    ));
    let tiny = TcsLimits {
        max_work: 256,
        ..limits
    };
    let enormous = CriticalExponent::Rational(rat(1_000_000_000, 1));
    assert!(matches!(
        enormous.verify(&branches, &tiny),
        Err(TcsError::LimitExceeded(_))
    ));
    let result = akra_bazzi(&branches, &monomial(&x, rat(2, 1), i32::MAX), &x, &limits).unwrap();
    assert!(matches!(
        result.akra_bazzi_integral(&x, &Symbol::new("p"), &limits),
        Err(TcsError::LimitExceeded(_))
    ));
}
#[test]
fn quotient_toll_accepts_nested_reciprocal_without_erasing_guards() {
    let x = Symbol::new("x");
    let limits = TcsLimits::default();
    let n = Expr::from(&x);
    let denominator = Expr::pow(logarithm(&x), 2).unwrap();
    let quotient = n.div(&denominator).unwrap();
    let power = monomial(&x, rat(1, 1), -2);
    let solve = |toll| master_theorem(rat(2, 1), rat(2, 1), toll, &x, &limits);
    assert_eq!(solve(&quotient).unwrap(), solve(&power).unwrap());
    assert_eq!(
        solve(&quotient).unwrap().theta(),
        &critical_growth(LogFactor::Power(rat(0, 1)))
    );
    let guarded =
        quotient.with_domain_condition(symrs_core::DomainCondition::NonZero(Expr::from(0)));
    assert!(matches!(solve(&guarded), Err(TcsError::Unsupported(_))));
}

#[test]
fn rational_log_tolls_cover_every_critical_case_and_symbolic_integrals() {
    let x = Symbol::new("x");
    let p = Symbol::new("p");
    let limits = TcsLimits::default();
    let log_x = logarithm(&x);
    let solve = |power, k| {
        let log_power = Expr::pow_rational(log_x.clone(), k).unwrap();
        let toll = Expr::mul([Expr::pow(Expr::from(&x), power).unwrap(), log_power]);
        master_theorem(rat(2, 1), rat(2, 1), &toll, &x, &limits).unwrap()
    };
    for (power, expected) in [
        (rat(1, 2), LogFactor::Power(rat(3, 2))),
        (rat(-1, 2), LogFactor::Power(rat(1, 2))),
        (rat(-1, 1), LogFactor::LogLog),
        (rat(-3, 2), LogFactor::Power(rat(0, 1))),
    ] {
        assert_eq!(solve(1, power).theta(), &critical_growth(expected));
    }
    let critical = solve(1, rat(1, 2));
    assert_eq!(
        critical.akra_bazzi_integral(&x, &p, &limits).unwrap(),
        Expr::mul([
            Expr::from(rat(2, 3)),
            Expr::pow_rational(log_x.clone(), rat(3, 2)).unwrap(),
        ])
    );
    let supercritical = solve(2, rat(1, 2));
    assert_eq!(
        supercritical.theta().log_factor,
        LogFactor::Power(rat(1, 2))
    );
    let expected_series = symrs::math::hypergeometric_pfq(
        &[Expr::from(rat(3, 2))],
        &[Expr::from(rat(5, 2))],
        log_x.clone(),
    )
    .unwrap();
    assert_eq!(
        supercritical.akra_bazzi_integral(&x, &p, &limits).unwrap(),
        Expr::mul([
            Expr::from(rat(2, 3)),
            Expr::pow_rational(log_x, rat(3, 2)).unwrap(),
            expected_series,
        ])
    );
}

#[test]
fn single_branch_finds_exact_exponents_beyond_the_bracket_grid() {
    let x = Symbol::new("x");
    let limits = TcsLimits::default();
    for (weight, divisor, expected) in [
        (rat(2, 1), rat(1 << 17, 1), rat(1, 17)),
        (rat(1, 2), rat(1 << 17, 1), rat(-1, 17)),
        (rat(3, 2).pow(5), rat(3, 2).pow(19), rat(5, 19)),
    ] {
        let result =
            master_theorem(weight.clone(), divisor.clone(), &Expr::from(1), &x, &limits).unwrap();
        assert_eq!(
            result.critical_exponent(),
            &CriticalExponent::Rational(expected)
        );
        assert!(
            result
                .critical_exponent()
                .verify(&[branch(weight, divisor.recip())], &limits)
                .unwrap()
        );
    }
    // The numerators of 2 and 8/3 falsely suggest 1/3 until the full branch is checked.
    let distinct = master_theorem(rat(2, 1), rat(8, 3), &Expr::from(1), &x, &limits).unwrap();
    assert!(matches!(
        distinct.critical_exponent(),
        CriticalExponent::Isolated { .. }
    ));
}

fn rat(num: i64, den: i64) -> BigRational {
    BigRational::new(num.into(), den.into())
}

fn branch(weight: BigRational, contraction: BigRational) -> RecurrenceBranch {
    RecurrenceBranch {
        weight,
        contraction,
    }
}

fn logarithm(x: &Symbol) -> Expr {
    Expr::apply("log", [Expr::from(x)])
}

fn monomial(x: &Symbol, q: BigRational, k: i32) -> Expr {
    let polynomial = if q.is_zero() {
        Expr::from(1)
    } else {
        Expr::pow_rational(Expr::from(x), q).unwrap()
    };
    let logarithmic = if k == 0 {
        Expr::from(1)
    } else {
        Expr::pow(logarithm(x), k).unwrap()
    };
    Expr::mul([polynomial, logarithmic])
}
