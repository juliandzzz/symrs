use num_bigint::BigInt;
use num_rational::BigRational;
use symrs::math::{
    bessel_i, bessel_j, bessel_k, bessel_y, cos_integral, cosh_integral, elliptic_f_derivative,
    erfc, erfi, exp_integral_ei, fresnel_c, fresnel_s, gamma, polylog, product_log, sin_integral,
    sinh_integral, zeta,
};
use symrs::{DomainCondition, Expr, Symbol, differentiate};

fn pow(base: Expr, exponent: i64) -> Expr {
    Expr::pow(base, BigInt::from(exponent)).expect("valid integer power")
}

fn sqrt(base: Expr, numerator: i64) -> Expr {
    Expr::pow_rational(
        base,
        BigRational::new(BigInt::from(numerator), BigInt::from(2)),
    )
    .expect("valid exact square root power")
}

fn rational(numerator: i64, denominator: i64) -> Expr {
    Expr::rational(numerator, denominator).expect("valid exact rational")
}

fn formula(expression: &Expr) -> String {
    expression
        .to_string()
        .split(" where ")
        .next()
        .expect("expression display has a formula")
        .to_owned()
}

fn assert_formula(actual: &Expr, expected: &Expr, family: &str) {
    assert_eq!(formula(actual), formula(expected), "{family}");
}

fn has_predicate(expression: &Expr, name: &str) -> bool {
    expression.domain_conditions().iter().any(|condition| {
        matches!(
            condition,
            DomainCondition::Predicate { name: actual, .. } if actual.as_ref() == name
        )
    })
}

fn has_nonzero(expression: &Expr, value: &Expr) -> bool {
    expression
        .domain_conditions()
        .contains(&DomainCondition::NonZero(value.clone()))
}

fn unsupported(expression: &Expr, variable: &Symbol) -> bool {
    matches!(
        differentiate(expression, variable),
        Err(symrs::DifferentiationError::UnsupportedFunction { .. })
            | Err(symrs::DifferentiationError::UnsupportedFunctionArity { .. })
    )
}

#[test]
fn real_special_integrals_have_exact_argument_derivatives_and_domains() {
    let x = Expr::symbol("x");
    let dx = Symbol::new("x");
    let square = pow(x.clone(), 2);
    let pi = Expr::exact_constant(symrs::ExactConstant::Pi);
    let root_pi_inverse = pow(sqrt(pi.clone(), 1), -1);
    let minus_square = Expr::mul([Expr::integer(-1), square.clone()]);

    let erfi_value = erfi(x.clone());
    assert_formula(
        &differentiate(&erfi_value, &dx).unwrap(),
        &Expr::mul([
            Expr::integer(2),
            root_pi_inverse.clone(),
            Expr::apply("exp", [square.clone()]),
        ]),
        "Erfi",
    );
    assert!(erfi_value.domain_conditions().is_empty());

    let erfc_value = erfc(x.clone());
    assert_formula(
        &differentiate(&erfc_value, &dx).unwrap(),
        &Expr::mul([
            Expr::integer(-2),
            root_pi_inverse,
            Expr::apply("exp", [minus_square]),
        ]),
        "Erfc",
    );
    assert!(erfc_value.domain_conditions().is_empty());

    let phase = Expr::mul([pi, square, rational(1, 2)]);
    for (family, value, expected) in [
        (
            "FresnelS",
            fresnel_s(x.clone()),
            Expr::apply("sin", [phase.clone()]),
        ),
        (
            "FresnelC",
            fresnel_c(x.clone()),
            Expr::apply("cos", [phase]),
        ),
    ] {
        assert_formula(&differentiate(&value, &dx).unwrap(), &expected, family);
        assert!(
            value.domain_conditions().is_empty(),
            "{family} is entire on R"
        );
    }

    let ei = exp_integral_ei(x.clone());
    let dei = differentiate(&ei, &dx).unwrap();
    assert_formula(
        &dei,
        &Expr::mul([Expr::apply("exp", [x.clone()]), pow(x.clone(), -1)]),
        "ExpIntegralEi",
    );
    assert!(has_nonzero(&ei, &x));
    assert!(has_nonzero(&dei, &x));

    for (family, value, numerator) in [
        (
            "SinIntegral",
            sin_integral(x.clone()),
            Expr::apply("sin", [x.clone()]),
        ),
        (
            "SinhIntegral",
            sinh_integral(x.clone()),
            Expr::apply("sinh", [x.clone()]),
        ),
    ] {
        let derivative = differentiate(&value, &dx).unwrap();
        assert_formula(
            &derivative,
            &Expr::mul([numerator, pow(x.clone(), -1)]),
            family,
        );
        // The quotient formula uses 1/x; this is a conservative expression-level guard
        // even though the named integral has its removable value at zero.
        assert!(has_nonzero(&derivative, &x), "{family} quotient guard");
        assert!(
            value.domain_conditions().is_empty(),
            "{family} source is entire"
        );
    }

    for (family, value, numerator) in [
        (
            "CosIntegral",
            cos_integral(x.clone()),
            Expr::apply("cos", [x.clone()]),
        ),
        (
            "CoshIntegral",
            cosh_integral(x.clone()),
            Expr::apply("cosh", [x.clone()]),
        ),
    ] {
        let derivative = differentiate(&value, &dx).unwrap();
        assert_formula(
            &derivative,
            &Expr::mul([numerator, pow(x.clone(), -1)]),
            family,
        );
        assert!(
            has_predicate(&value, "symrs::math::real_positive"),
            "{family} source domain"
        );
        assert!(
            has_predicate(&derivative, "symrs::math::real_positive"),
            "{family} derivative domain"
        );
    }

    let product_log = product_log(x.clone()).expect("symbolic principal real ProductLog");
    let dproduct_log = differentiate(&product_log, &dx).unwrap();
    let w = Expr::apply("ProductLog", [x.clone()]);
    let expected_product_log = Expr::mul([
        Expr::apply("exp", [Expr::mul([Expr::integer(-1), w.clone()])]),
        pow(Expr::add([Expr::integer(1), w]), -1),
    ]);
    assert_formula(&dproduct_log, &expected_product_log, "ProductLog");
    assert!(has_predicate(
        &product_log,
        "symrs::math::real_product_log_domain"
    ));
    assert!(has_predicate(
        &dproduct_log,
        "symrs::math::real_product_log_domain"
    ));
    assert!(has_predicate(
        &dproduct_log,
        "symrs::math::real_product_log_derivative_domain"
    ));
    assert!(unsupported(
        &Expr::apply("ProductLog", [x.clone(), x.clone()]),
        &dx
    ));
}

#[test]
fn logarithmic_integral_and_integer_polylogs_are_exactly_guarded() {
    let x = Expr::symbol("x");
    let dx = Symbol::new("x");
    let logarithmic_integral = Expr::apply("LogIntegral", [x.clone()]);
    let dli = differentiate(&logarithmic_integral, &dx).unwrap();
    assert_formula(
        &dli,
        &pow(Expr::apply("log", [x.clone()]), -1),
        "LogIntegral",
    );
    assert!(has_predicate(&dli, "symrs::math::real_log_integral_domain"));
    assert!(unsupported(
        &Expr::apply("LogIntegral", [x.clone(), x.clone()]),
        &dx
    ));

    let one_minus_x = Expr::add([Expr::integer(1), Expr::mul([Expr::integer(-1), x.clone()])]);
    let expected = [
        (
            -1,
            Expr::add([
                pow(one_minus_x.clone(), -2),
                Expr::mul([Expr::integer(2), x.clone(), pow(one_minus_x.clone(), -3)]),
            ]),
        ),
        (
            0,
            Expr::add([
                Expr::mul([x.clone(), pow(one_minus_x.clone(), -2)]),
                pow(one_minus_x.clone(), -1),
            ]),
        ),
        (1, pow(one_minus_x.clone(), -1)),
        (
            2,
            Expr::mul([
                Expr::integer(-1),
                pow(x.clone(), -1),
                Expr::apply("log", [one_minus_x.clone()]),
            ]),
        ),
        (
            3,
            Expr::mul([
                Expr::apply("PolyLog", [Expr::integer(2), x.clone()]),
                pow(x.clone(), -1),
            ]),
        ),
    ];
    for (order, expected_rhs) in expected {
        let value = polylog(order, x.clone()).unwrap();
        let derivative = differentiate(&value, &dx).unwrap();
        assert_formula(&derivative, &expected_rhs, &format!("PolyLog({order}, x)"));
        if order >= 2 {
            assert!(has_predicate(
                &value,
                "symrs::math::real_open_unit_interval"
            ));
            assert!(has_predicate(
                &derivative,
                "symrs::math::real_open_unit_interval"
            ));
        }
        if order <= 0 {
            assert!(has_nonzero(&value, &one_minus_x));
            assert!(has_nonzero(&derivative, &one_minus_x));
        }
        if order == 1 {
            assert!(has_predicate(
                &value,
                "symrs::math::real_polylog_order_one_convergence_domain"
            ));
            assert!(has_predicate(
                &derivative,
                "symrs::math::real_polylog_order_one_convergence_domain"
            ));
        }
    }
    // Symbolic-order PolyLog is accepted as an exact named value because the
    // order-independent identity d/dx Li_s(x) = Li_{s-1}(x)/x is exact for |x|<1.
    // Differentiation with respect to the order itself remains unsupported.
    let symbolic_order = Expr::symbol("s");
    let symbolic_polylog = Expr::apply("PolyLog", [symbolic_order.clone(), x.clone()]);
    let symbolic_derivative = differentiate(&symbolic_polylog, &dx).unwrap();
    assert_formula(
        &symbolic_derivative,
        &Expr::mul([
            Expr::apply(
                "PolyLog",
                [Expr::add([symbolic_order, Expr::integer(-1)]), x.clone()],
            ),
            pow(x.clone(), -1),
        ]),
        "symbolic-order PolyLog argument derivative",
    );
    assert!(has_predicate(
        &symbolic_derivative,
        "symrs::math::real_open_unit_interval"
    ));
    assert!(unsupported(&symbolic_polylog, &Symbol::new("s")));
    assert!(
        polylog(2, Expr::integer(2)).is_err(),
        "reject outside |x|<1"
    );
}

#[test]
fn elliptic_and_hypergeometric_derivatives_check_argument_and_parameter_support() {
    let phi = Expr::symbol("phi");
    let k = Expr::symbol("k");
    let n = Expr::symbol("n");
    let dphi = Symbol::new("phi");
    let sin2 = pow(Expr::apply("sin", [phi.clone()]), 2);
    let radicand = Expr::add([
        Expr::integer(1),
        Expr::mul([Expr::integer(-1), pow(k.clone(), 2), sin2.clone()]),
    ]);
    let modulus_guard = "symrs::math::elliptic_integral_real_domain";

    let ef = Expr::apply("EllipticF", [phi.clone(), k.clone()]);
    let def = differentiate(&ef, &dphi).unwrap();
    assert_formula(
        &def,
        &sqrt(radicand.clone(), -1),
        "EllipticF amplitude derivative",
    );
    assert!(has_predicate(&def, modulus_guard));
    let dk = differentiate(&ef, &Symbol::new("k")).unwrap();
    assert_formula(
        &dk,
        &elliptic_f_derivative(&[phi.clone(), k.clone()], 1).unwrap(),
        "EllipticF modulus derivative",
    );
    assert!(has_predicate(&dk, modulus_guard));

    let ee = Expr::apply("EllipticE", [phi.clone(), k.clone()]);
    let dee = differentiate(&ee, &dphi).unwrap();
    assert_formula(
        &dee,
        &sqrt(radicand.clone(), 1),
        "EllipticE amplitude derivative",
    );
    assert!(has_predicate(&dee, modulus_guard));
    assert!(
        unsupported(&ee, &Symbol::new("k")),
        "EllipticE modulus derivative unsupported"
    );

    let epi = Expr::apply("EllipticPi", [n.clone(), phi.clone(), k.clone()]);
    let depi = differentiate(&epi, &dphi).unwrap();
    let expected_pi = Expr::mul([
        pow(
            Expr::add([
                Expr::integer(1),
                Expr::mul([Expr::integer(-1), n.clone(), sin2]),
            ]),
            -1,
        ),
        sqrt(radicand, -1),
    ]);
    assert_formula(&depi, &expected_pi, "EllipticPi amplitude derivative");
    assert!(has_predicate(&depi, "symrs::math::elliptic_pi_real_domain"));
    assert!(
        unsupported(&epi, &Symbol::new("n")),
        "EllipticPi characteristic derivative unsupported"
    );
    assert!(
        unsupported(&epi, &Symbol::new("k")),
        "EllipticPi modulus derivative unsupported"
    );
    assert!(
        unsupported(
            &Expr::apply("EllipticF", [phi.clone(), Expr::integer(1)]),
            &dphi,
        ),
        "known |k|=1 input is rejected"
    );

    let a = Expr::symbol("a");
    let b = Expr::symbol("b");
    let c = Expr::symbol("c");
    let x = Expr::symbol("x");
    let dx = Symbol::new("x");
    let hyp = Expr::apply(
        "Hypergeometric2F1",
        [a.clone(), b.clone(), c.clone(), x.clone()],
    );
    let dhyp = differentiate(&hyp, &dx).unwrap();
    let hyp_expected = Expr::mul([
        a.clone(),
        b.clone(),
        pow(c.clone(), -1),
        Expr::apply(
            "Hypergeometric2F1",
            [
                Expr::add([a.clone(), Expr::integer(1)]),
                Expr::add([b.clone(), Expr::integer(1)]),
                Expr::add([c.clone(), Expr::integer(1)]),
                x.clone(),
            ],
        ),
    ]);
    assert_formula(&dhyp, &hyp_expected, "Hypergeometric2F1 x derivative");
    assert!(has_predicate(
        &dhyp,
        "symrs::math::hypergeometric_lower_parameters_regular"
    ));
    assert!(has_predicate(&dhyp, "symrs::math::real_open_unit_interval"));
    assert!(
        unsupported(&hyp, &Symbol::new("a")),
        "2F1 parameter derivative unsupported"
    );
    assert!(unsupported(
        &Expr::apply(
            "Hypergeometric2F1",
            [a.clone(), b.clone(), Expr::integer(0), x.clone()]
        ),
        &dx,
    ));
    assert!(unsupported(
        &Expr::apply(
            "Hypergeometric2F1",
            [a.clone(), b.clone(), c.clone(), Expr::integer(2)]
        ),
        &dx,
    ));

    let b1 = Expr::symbol("b1");
    let b2 = Expr::symbol("b2");
    let appell = Expr::apply(
        "AppellF1",
        [
            a.clone(),
            b1.clone(),
            b2.clone(),
            c.clone(),
            x.clone(),
            phi.clone(),
        ],
    );
    let dx_value = differentiate(&appell, &dx).unwrap();
    let dx_expected = Expr::mul([
        a.clone(),
        b1.clone(),
        pow(c.clone(), -1),
        Expr::apply(
            "AppellF1",
            [
                Expr::add([a.clone(), Expr::integer(1)]),
                Expr::add([b1.clone(), Expr::integer(1)]),
                b2.clone(),
                Expr::add([c.clone(), Expr::integer(1)]),
                x.clone(),
                phi.clone(),
            ],
        ),
    ]);
    assert_formula(&dx_value, &dx_expected, "AppellF1 x derivative");
    assert!(has_predicate(
        &dx_value,
        "symrs::math::hypergeometric_lower_parameters_regular"
    ));
    assert!(has_predicate(
        &dx_value,
        "symrs::math::real_open_unit_interval"
    ));
    let dy_value = differentiate(&appell, &Symbol::new("phi")).unwrap();
    let dy_expected = Expr::mul([
        a.clone(),
        b2.clone(),
        pow(c.clone(), -1),
        Expr::apply(
            "AppellF1",
            [
                Expr::add([a.clone(), Expr::integer(1)]),
                b1.clone(),
                Expr::add([b2.clone(), Expr::integer(1)]),
                Expr::add([c.clone(), Expr::integer(1)]),
                x.clone(),
                phi.clone(),
            ],
        ),
    ]);
    assert_formula(&dy_value, &dy_expected, "AppellF1 y derivative");
    assert!(
        unsupported(&appell, &Symbol::new("a")),
        "AppellF1 parameter derivative unsupported"
    );
    assert!(unsupported(
        &Expr::apply(
            "AppellF1",
            [
                a.clone(),
                b1.clone(),
                b2.clone(),
                c.clone(),
                Expr::integer(2),
                phi.clone(),
            ]
        ),
        &dx,
    ));
}

#[test]
fn gamma_polygamma_and_bessel_families_keep_domains_and_reject_parameters() {
    let x = Expr::symbol("x");
    let dx = Symbol::new("x");
    let gamma_value = gamma(&x).unwrap();
    let dgamma = differentiate(&gamma_value, &dx).unwrap();
    assert_formula(
        &dgamma,
        &Expr::mul([
            Expr::apply("gamma", [x.clone()]),
            Expr::apply("digamma", [x.clone()]),
        ]),
        "Gamma",
    );
    assert!(has_predicate(
        &gamma_value,
        "symrs::math::real_gamma_domain"
    ));
    assert!(has_predicate(&dgamma, "symrs::math::real_gamma_domain"));
    assert!(
        gamma(&Expr::integer(0)).is_err(),
        "Gamma pole must be rejected"
    );
    assert!(unsupported(
        &Expr::apply("Gamma", [x.clone(), x.clone()]),
        &dx
    ));

    let pgamma = Expr::apply("PolyGamma", [Expr::integer(1), x.clone()]);
    let dpgamma = differentiate(&pgamma, &dx).unwrap();
    assert_formula(
        &dpgamma,
        &Expr::apply("PolyGamma", [Expr::integer(2), x.clone()]),
        "PolyGamma",
    );
    assert!(has_predicate(
        &dpgamma,
        "symrs::math::real_polygamma_domain"
    ));
    assert!(unsupported(
        &Expr::apply("PolyGamma", [Expr::symbol("m"), x.clone()]),
        &dx
    ));
    assert!(unsupported(
        &Expr::apply("PolyGamma", [Expr::integer(-1), x.clone()]),
        &dx
    ));

    for (family, constructor, expected, domain) in [
        (
            "BesselJ",
            bessel_j(2, x.clone()).unwrap(),
            Expr::mul([
                rational(1, 2),
                Expr::add([
                    Expr::apply("BesselJ", [Expr::integer(1), x.clone()]),
                    Expr::mul([
                        Expr::integer(-1),
                        Expr::apply("BesselJ", [Expr::integer(3), x.clone()]),
                    ]),
                ]),
            ]),
            None,
        ),
        (
            "BesselI",
            bessel_i(2, x.clone()).unwrap(),
            Expr::mul([
                rational(1, 2),
                Expr::add([
                    Expr::apply("BesselI", [Expr::integer(1), x.clone()]),
                    Expr::apply("BesselI", [Expr::integer(3), x.clone()]),
                ]),
            ]),
            None,
        ),
        (
            "BesselK",
            bessel_k(2, x.clone()).unwrap(),
            Expr::mul([
                rational(-1, 2),
                Expr::add([
                    Expr::apply("BesselK", [Expr::integer(1), x.clone()]),
                    Expr::apply("BesselK", [Expr::integer(3), x.clone()]),
                ]),
            ]),
            Some("symrs::math::real_positive"),
        ),
        (
            "BesselY",
            bessel_y(2, x.clone()).unwrap(),
            Expr::mul([
                rational(1, 2),
                Expr::add([
                    Expr::apply("BesselY", [Expr::integer(1), x.clone()]),
                    Expr::mul([
                        Expr::integer(-1),
                        Expr::apply("BesselY", [Expr::integer(3), x.clone()]),
                    ]),
                ]),
            ]),
            Some("symrs::math::real_positive"),
        ),
    ] {
        let derivative = differentiate(&constructor, &dx).unwrap();
        assert_formula(&derivative, &expected, family);
        if let Some(domain) = domain {
            assert!(
                has_predicate(&constructor, domain),
                "{family} constructor domain"
            );
            assert!(
                has_predicate(&derivative, domain),
                "{family} derivative domain"
            );
        } else {
            assert!(
                constructor.domain_conditions().is_empty(),
                "{family} is entire"
            );
        }
        if matches!(family, "BesselK" | "BesselY") {
            assert!(bessel_k(1, Expr::integer(0)).is_err());
            assert!(bessel_y(1, Expr::integer(0)).is_err());
        }
        let varying_order = Expr::apply(family, [Expr::symbol("m"), x.clone()]);
        assert!(
            unsupported(&varying_order, &dx),
            "{family} varying order fails closed"
        );
    }
}

#[test]
fn zeta_keeps_exact_values_and_loggamma_differentiates_to_polygamma() {
    let z = zeta(2).unwrap();
    assert!(formula(&z).contains("zeta(2)"));
    assert_eq!(
        zeta(-1).unwrap().as_rational().unwrap().to_string(),
        "-1/12"
    );
    assert!(unsupported(
        &Expr::apply("zeta", [Expr::symbol("s")]),
        &Symbol::new("s")
    ));
    assert!(zeta(1).is_err(), "Zeta pole must be rejected");

    let x = Expr::symbol("x");
    let log_gamma = Expr::apply("LogGamma", [x.clone()]);
    let derivative = differentiate(&log_gamma, &Symbol::new("x")).unwrap();
    assert_formula(
        &derivative,
        &Expr::apply("PolyGamma", [Expr::integer(0), x]),
        "LogGamma",
    );
    assert!(has_predicate(
        &derivative,
        "symrs::math::real_polygamma_domain"
    ));
}
