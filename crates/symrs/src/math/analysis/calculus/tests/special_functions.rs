use super::*;

#[test]
fn special_function_derivatives_use_exact_chain_rules_and_guards() {
    use super::{REAL_ERF_DOMAIN_PREDICATE, REAL_GAMMA_DOMAIN_PREDICATE, differentiate};
    use crate::math::special::polylog::REAL_POLYLOG_ORDER_ONE_DOMAIN_PREDICATE;
    let x = Expr::symbol("x");
    let variable = Symbol::new("x");
    let erf = Expr::apply("erf", [x.clone()]);
    let derf = differentiate(&erf, &variable).unwrap();
    assert!(derf.to_string().contains("Pi^(1/2)"));
    assert!(
        derf.domain_conditions()
            .contains(&DomainCondition::predicate(
                REAL_ERF_DOMAIN_PREDICATE,
                [x.clone()]
            ))
    );
    let gamma = Expr::apply("gamma", [x.clone()]);
    let dgamma = differentiate(&gamma, &variable).unwrap();
    assert!(
        dgamma
            .domain_conditions()
            .contains(&DomainCondition::predicate(
                REAL_GAMMA_DOMAIN_PREDICATE,
                [x.clone()]
            ))
    );
    let digamma = differentiate(&Expr::apply("digamma", [x.clone()]), &variable).unwrap();
    assert!(digamma.to_string().contains("trigamma"));
    let li1 = Expr::apply("PolyLog", [Expr::integer(1), x.clone()]);
    let dli1 = differentiate(&li1, &variable).unwrap();
    assert!(
        dli1.domain_conditions()
            .contains(&DomainCondition::predicate(
                REAL_POLYLOG_ORDER_ONE_DOMAIN_PREDICATE,
                [x.clone()]
            ))
    );
    let li2 = Expr::apply("PolyLog", [Expr::integer(2), x.clone()]);
    let dli2 = differentiate(&li2, &variable).unwrap();
    assert!(
        dli2.domain_conditions()
            .contains(&DomainCondition::NonZero(x.clone()))
    );
    let order = Expr::symbol("n");
    let symbolic_polylog = Expr::apply("PolyLog", [order.clone(), x.clone()]);
    let symbolic_derivative = differentiate(&symbolic_polylog, &variable).unwrap();
    let expected_symbolic_derivative = Expr::mul([
        crate::math::special::polylog::polylog_with_order(
            Expr::add([order, Expr::integer(-1)]),
            x.clone(),
        )
        .unwrap(),
        Expr::pow(x.clone(), -1).unwrap(),
    ]);
    assert_eq!(symbolic_derivative, expected_symbolic_derivative);
    assert!(
        symbolic_derivative
            .domain_conditions()
            .contains(&DomainCondition::predicate(
                REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE,
                [x.clone()]
            ))
    );
    assert!(matches!(
        differentiate(&symbolic_polylog, &Symbol::new("n")),
        Err(DifferentiationError::UnsupportedFunction { .. })
    ));
    assert!(matches!(
        differentiate(&Expr::apply("PolyLog", [x.clone(), x.clone()]), &variable),
        Err(DifferentiationError::UnsupportedFunction { .. })
    ));
    let bessel = Expr::apply("BesselJ", [Expr::integer(2), x.clone()]);
    assert!(
        differentiate(&bessel, &variable)
            .unwrap()
            .to_string()
            .contains("BesselJ")
    );
    let hyper = Expr::apply(
        "HypergeometricPFQ",
        [Expr::integer(0), Expr::integer(0), x.clone()],
    );
    assert!(
        differentiate(&hyper, &variable)
            .unwrap()
            .to_string()
            .contains("HypergeometricPFQ")
    );
}

#[test]
fn elliptic_and_hypergeometric_heads_dispatch_exact_chain_rules() {
    use crate::math::{
        appell_f1, appell_f1_x_derivative, appell_f1_y_derivative, elliptic_e,
        elliptic_e_derivative, elliptic_f, elliptic_f_derivative, elliptic_pi,
        elliptic_pi_derivative, hypergeometric_2f1, hypergeometric_2f1_x_derivative,
    };

    let x = Expr::symbol("x");
    let k = Expr::symbol("k");
    let variable = Symbol::new("x");

    for (source, expected) in [
        (
            elliptic_f(&[x.clone(), k.clone()]).expect("EllipticF"),
            elliptic_f_derivative(&[x.clone(), k.clone()], 0).expect("d EllipticF/d phi"),
        ),
        (
            elliptic_e(&[x.clone(), k.clone()]).expect("EllipticE"),
            elliptic_e_derivative(&[x.clone(), k.clone()], 0).expect("d EllipticE/d phi"),
        ),
        (
            elliptic_pi(&[Expr::symbol("n"), x.clone(), k.clone()]).expect("EllipticPi"),
            elliptic_pi_derivative(&[Expr::symbol("n"), x.clone(), k.clone()], 1)
                .expect("d EllipticPi/d phi"),
        ),
        (
            hypergeometric_2f1(&[
                Expr::symbol("a"),
                Expr::symbol("b"),
                Expr::symbol("c"),
                x.clone(),
            ])
            .expect("Hypergeometric2F1"),
            hypergeometric_2f1_x_derivative(&[
                Expr::symbol("a"),
                Expr::symbol("b"),
                Expr::symbol("c"),
                x.clone(),
            ])
            .expect("d Hypergeometric2F1/d x"),
        ),
    ] {
        assert_eq!(differentiate(&source, &variable), Ok(expected));
    }

    let appell_arguments = [
        Expr::symbol("a"),
        Expr::symbol("b1"),
        Expr::symbol("b2"),
        Expr::symbol("c"),
        x.clone(),
        x.clone(),
    ];
    let appell = appell_f1(&appell_arguments).expect("AppellF1");
    let appell_expected = Expr::add([
        appell_f1_x_derivative(&appell_arguments).expect("d AppellF1/d x"),
        appell_f1_y_derivative(&appell_arguments).expect("d AppellF1/d y"),
    ]);
    assert_eq!(differentiate(&appell, &variable), Ok(appell_expected));
    assert!(matches!(
        differentiate(&appell, &Symbol::new("b1")),
        Err(DifferentiationError::UnsupportedFunction { function })
            if function == "AppellF1"
    ));

    let f = elliptic_f(&[x.clone(), k.clone()]).expect("EllipticF source");
    assert_eq!(
        differentiate(&f, &Symbol::new("k")).unwrap(),
        elliptic_f_derivative(&[x.clone(), k], 1).unwrap()
    );
    let hypergeometric = hypergeometric_2f1(&[
        Expr::symbol("a"),
        Expr::symbol("b"),
        Expr::symbol("c"),
        x.clone(),
    ])
    .expect("Hypergeometric2F1 source");
    assert!(matches!(
        differentiate(&hypergeometric, &Symbol::new("a")),
        Err(DifferentiationError::UnsupportedFunction { function })
            if function == "Hypergeometric2F1"
    ));
    assert!(matches!(
        differentiate(&Expr::apply("EllipticE", [x.clone()]), &variable),
        Err(DifferentiationError::UnsupportedFunctionArity {
            function,
            expected: 2,
            actual: 1,
        }) if function == "EllipticE"
    ));

    let phi = Expr::symbol("phi");
    let modulus = Expr::symbol("modulus");
    let constant_elliptic = Expr::apply("EllipticF", [phi.clone(), modulus.clone()]);
    let constant_derivative =
        differentiate(&constant_elliptic, &Symbol::new("z")).expect("constant derivative");
    assert!(
        constant_derivative
            .domain_conditions()
            .contains(&DomainCondition::predicate(
                "symrs::math::elliptic_integral_real_domain",
                [phi, modulus],
            ))
    );
}

#[test]
fn special_integral_heads_have_exact_derivatives_and_chain_rule() {
    use super::REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE;
    use crate::math::special::integrals::{
        REAL_PRODUCT_LOG_DERIVATIVE_DOMAIN_PREDICATE, REAL_PRODUCT_LOG_DOMAIN_PREDICATE,
    };
    let x = Expr::symbol("x");
    let variable = Symbol::new("x");
    let root_pi = Expr::pow_rational(
        Expr::exact_constant(ExactConstant::Pi),
        BigRational::new(BigInt::one(), BigInt::from(2)),
    )
    .unwrap();
    let inv_root_pi = Expr::pow(root_pi.clone(), -1).unwrap();
    let square = Expr::pow(x.clone(), 2).unwrap();
    let expected: [(&str, Expr); 9] = [
        (
            "Erfi",
            Expr::mul([
                Expr::integer(2),
                inv_root_pi.clone(),
                Expr::apply("exp", [square.clone()]),
            ]),
        ),
        (
            "Erfc",
            Expr::mul([
                Expr::integer(-2),
                inv_root_pi,
                Expr::apply("exp", [Expr::mul([Expr::integer(-1), square.clone()])]),
            ]),
        ),
        (
            "FresnelS",
            Expr::apply(
                "sin",
                [Expr::mul([
                    Expr::exact_constant(ExactConstant::Pi),
                    square.clone(),
                    Expr::rational(1, 2).unwrap(),
                ])],
            ),
        ),
        (
            "FresnelC",
            Expr::apply(
                "cos",
                [Expr::mul([
                    Expr::exact_constant(ExactConstant::Pi),
                    square.clone(),
                    Expr::rational(1, 2).unwrap(),
                ])],
            ),
        ),
        (
            "SinIntegral",
            Expr::mul([Expr::apply("sin", [x.clone()]), power(x.clone(), -1)]),
        ),
        (
            "SinhIntegral",
            Expr::mul([Expr::apply("sinh", [x.clone()]), power(x.clone(), -1)]),
        ),
        (
            "ExpIntegralEi",
            Expr::mul([Expr::apply("exp", [x.clone()]), power(x.clone(), -1)]),
        ),
        (
            "CosIntegral",
            Expr::mul([Expr::apply("cos", [x.clone()]), power(x.clone(), -1)])
                .with_domain_condition(positive(x.clone())),
        ),
        (
            "CoshIntegral",
            Expr::mul([Expr::apply("cosh", [x.clone()]), power(x.clone(), -1)])
                .with_domain_condition(positive(x.clone())),
        ),
    ];
    for (head, rhs) in expected {
        let derivative = differentiate(&Expr::apply(head, [x.clone()]), &variable).unwrap();
        assert_eq!(derivative, rhs, "{head}");
    }
    let twice = Expr::mul([Expr::integer(2), x.clone()]);
    let chain = differentiate(&Expr::apply("Erfi", [twice.clone()]), &variable).unwrap();
    let expected_chain = Expr::mul([
        Expr::integer(2),
        Expr::pow(root_pi, -1).unwrap(),
        Expr::apply("exp", [Expr::pow(twice, 2).unwrap()]),
        Expr::integer(2),
    ]);
    assert_eq!(chain, expected_chain);

    let ei = differentiate(&Expr::apply("ExpIntegralEi", [x.clone()]), &variable).unwrap();
    assert!(
        ei.domain_conditions()
            .contains(&DomainCondition::NonZero(x.clone()))
    );
    for head in ["CosIntegral", "CoshIntegral"] {
        let derivative = differentiate(&Expr::apply(head, [x.clone()]), &variable).unwrap();
        assert!(
            derivative
                .domain_conditions()
                .contains(&positive(x.clone())),
            "{head}"
        );
    }

    let product_log = differentiate(&Expr::apply("ProductLog", [x.clone()]), &variable).unwrap();
    assert!(
        !product_log
            .domain_conditions()
            .contains(&DomainCondition::NonZero(x.clone()))
    );
    assert!(
        product_log
            .domain_conditions()
            .contains(&DomainCondition::predicate(
                REAL_PRODUCT_LOG_DOMAIN_PREDICATE,
                [x.clone()]
            ))
    );

    let product_log_argument = Expr::mul([Expr::integer(2), x.clone()]);
    let product_log_chain = differentiate(
        &Expr::apply("ProductLog", [product_log_argument.clone()]),
        &variable,
    )
    .unwrap();
    let w = crate::math::special::integrals::product_log(product_log_argument.clone()).unwrap();
    let expected_product_log_chain = Expr::mul([
        Expr::integer(2),
        Expr::apply("exp", [Expr::mul([Expr::integer(-1), w.clone()])]),
        Expr::pow(Expr::add([Expr::integer(1), w]), -1).unwrap(),
    ])
    .with_domain_condition(DomainCondition::predicate(
        REAL_PRODUCT_LOG_DERIVATIVE_DOMAIN_PREDICATE,
        [product_log_argument],
    ));
    assert_eq!(product_log_chain, expected_product_log_chain);
    assert!(
        product_log
            .domain_conditions()
            .contains(&DomainCondition::predicate(
                REAL_PRODUCT_LOG_DERIVATIVE_DOMAIN_PREDICATE,
                [x.clone()]
            ))
    );

    let li3 = differentiate(
        &Expr::apply("PolyLog", [Expr::integer(3), x.clone()]),
        &variable,
    )
    .unwrap();
    assert!(li3.to_string().contains("PolyLog(2, x)"));
    assert!(
        li3.domain_conditions()
            .contains(&DomainCondition::NonZero(x.clone()))
    );
    let li7 = differentiate(
        &Expr::apply("PolyLog", [Expr::integer(7), x.clone()]),
        &variable,
    )
    .unwrap();
    assert!(li7.to_string().contains("PolyLog(6, x)"));
    assert!(
        li7.domain_conditions()
            .contains(&DomainCondition::predicate(
                REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE,
                [x.clone()],
            ))
    );
    let symbolic_order = Expr::symbol("n");
    let symbolic_polylog_derivative = differentiate(
        &Expr::apply("PolyLog", [symbolic_order.clone(), x.clone()]),
        &variable,
    )
    .unwrap();
    let lower_order = Expr::add([symbolic_order, Expr::integer(-1)]);
    let expected_symbolic_polylog_derivative = Expr::mul([
        crate::math::special::polylog::polylog_with_order(lower_order, x.clone()).unwrap(),
        Expr::pow(x.clone(), -1).unwrap(),
    ]);
    assert_eq!(
        symbolic_polylog_derivative,
        expected_symbolic_polylog_derivative
    );
    assert!(matches!(
        differentiate(&Expr::apply("PolyLog", [x.clone(), x]), &variable),
        Err(DifferentiationError::UnsupportedFunction { .. })
    ));
}

#[test]
fn gamma_polygamma_log_integral_and_erf_derivatives_are_guarded() {
    let x = Expr::symbol("x");
    let variable = Symbol::new("x");

    let gamma = differentiate(&Expr::apply("Gamma", [x.clone()]), &variable).unwrap();
    assert!(gamma.to_string().contains("gamma(x)"));
    assert!(gamma.to_string().contains("digamma(x)"));
    assert!(
        gamma
            .domain_conditions()
            .contains(&DomainCondition::predicate(
                REAL_GAMMA_DOMAIN_PREDICATE,
                [x.clone()]
            ))
    );

    let polygamma = differentiate(
        &Expr::apply("PolyGamma", [Expr::integer(2), x.clone()]),
        &variable,
    )
    .unwrap();
    assert!(polygamma.to_string().contains("PolyGamma(3, x)"));
    assert!(
        polygamma
            .domain_conditions()
            .contains(&DomainCondition::predicate(
                crate::math::special::polygamma::REAL_POLYGAMMA_DOMAIN_PREDICATE,
                [Expr::integer(3), x.clone()]
            ))
    );
    let twice = Expr::mul([Expr::integer(2), x.clone()]);
    let polygamma_chain = differentiate(
        &Expr::apply("PolyGamma", [Expr::integer(0), twice.clone()]),
        &variable,
    )
    .unwrap();
    assert!(polygamma_chain.to_string().contains("2*PolyGamma(1, 2*x)"));
    assert!(matches!(
        differentiate(&Expr::apply("PolyGamma", [x.clone(), x.clone()]), &variable),
        Err(DifferentiationError::UnsupportedFunction { .. })
    ));

    let logarithmic_integral =
        differentiate(&Expr::apply("LogIntegral", [x.clone()]), &variable).unwrap();
    assert!(logarithmic_integral.to_string().contains("log(x)^-1"));
    assert!(
        logarithmic_integral
            .domain_conditions()
            .contains(&DomainCondition::predicate(
                REAL_LOG_INTEGRAL_DOMAIN_PREDICATE,
                [x.clone()]
            ))
    );
    let li_chain = differentiate(&Expr::apply("LogIntegral", [twice]), &variable).unwrap();
    assert!(li_chain.to_string().contains("log(2*x)^-1"));
    assert!(
        li_chain
            .domain_conditions()
            .contains(&DomainCondition::predicate(
                REAL_LOG_INTEGRAL_DOMAIN_PREDICATE,
                [Expr::mul([Expr::integer(2), x.clone()])]
            ))
    );

    let erf = differentiate(&Expr::apply("Erf", [x.clone()]), &variable).unwrap();
    assert!(erf.to_string().contains("exp(-x^2)"));
    assert!(
        erf.domain_conditions()
            .contains(&DomainCondition::predicate(REAL_ERF_DOMAIN_PREDICATE, [x]))
    );
}

#[test]
fn elliptic_and_hypergeometric_derivatives_chain_supported_arguments() {
    use crate::math::special::elliptic::{
        ELLIPTIC_INTEGRAL_REAL_DOMAIN_PREDICATE, ELLIPTIC_PI_REAL_DOMAIN_PREDICATE,
        appell_f1_x_derivative, appell_f1_y_derivative, elliptic_e_derivative,
        elliptic_f_derivative, elliptic_pi_derivative, hypergeometric_2f1_x_derivative,
    };
    let x = Expr::symbol("x");
    let variable = Symbol::new("x");
    let k = Expr::symbol("k");
    let f_args = [x.clone(), k.clone()];
    let f_expected = elliptic_f_derivative(&f_args, 0).unwrap();
    let f = differentiate(&Expr::apply("EllipticF", f_args.clone()), &variable).unwrap();
    assert_eq!(f, f_expected);
    assert!(f.domain_conditions().contains(&DomainCondition::predicate(
        ELLIPTIC_INTEGRAL_REAL_DOMAIN_PREDICATE,
        f_args.iter().cloned(),
    )));

    let e_args = [x.clone(), k.clone()];
    assert_eq!(
        differentiate(&Expr::apply("EllipticE", e_args.clone()), &variable).unwrap(),
        elliptic_e_derivative(&e_args, 0).unwrap(),
    );

    let pi_args = [Expr::symbol("n"), x.clone(), k.clone()];
    let dpi = differentiate(&Expr::apply("EllipticPi", pi_args.clone()), &variable).unwrap();
    assert_eq!(dpi, elliptic_pi_derivative(&pi_args, 1).unwrap());
    assert!(
        dpi.domain_conditions()
            .contains(&DomainCondition::predicate(
                ELLIPTIC_PI_REAL_DOMAIN_PREDICATE,
                pi_args.iter().cloned(),
            ))
    );

    let hyp_args = [
        Expr::symbol("a"),
        Expr::symbol("b"),
        Expr::symbol("c"),
        x.clone(),
    ];
    let dhyp = differentiate(
        &Expr::apply("Hypergeometric2F1", hyp_args.clone()),
        &variable,
    )
    .unwrap();
    assert_eq!(dhyp, hypergeometric_2f1_x_derivative(&hyp_args).unwrap());
    assert!(
        dhyp.domain_conditions()
            .contains(&open_unit_interval(x.clone()))
    );

    let appell_args = [
        Expr::symbol("a"),
        Expr::symbol("b1"),
        Expr::symbol("b2"),
        Expr::symbol("c"),
        x.clone(),
        Expr::symbol("y"),
    ];
    let dx = differentiate(&Expr::apply("AppellF1", appell_args.clone()), &variable).unwrap();
    assert_eq!(dx, appell_f1_x_derivative(&appell_args).unwrap());
    assert!(
        dx.domain_conditions()
            .contains(&open_unit_interval(x.clone()))
    );
    let dy = differentiate(
        &Expr::apply("AppellF1", appell_args.clone()),
        &Symbol::new("y"),
    )
    .unwrap();
    assert_eq!(dy, appell_f1_y_derivative(&appell_args).unwrap());

    let twice_x = Expr::mul([Expr::integer(2), x]);
    let composed = [
        appell_args[0].clone(),
        appell_args[1].clone(),
        appell_args[2].clone(),
        appell_args[3].clone(),
        twice_x.clone(),
        appell_args[5].clone(),
    ];
    let actual = differentiate(&Expr::apply("AppellF1", composed.clone()), &variable).unwrap();
    assert_eq!(
        actual,
        Expr::mul([appell_f1_x_derivative(&composed).unwrap(), Expr::integer(2)])
    );

    let varying_modulus = [Expr::symbol("phi"), Expr::symbol("x")];
    assert_eq!(
        differentiate(
            &Expr::apply("EllipticF", varying_modulus.clone()),
            &variable
        )
        .unwrap(),
        elliptic_f_derivative(&varying_modulus, 1).unwrap()
    );
}
