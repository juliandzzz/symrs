use super::{
    ELLIPTIC_INTEGRAL_REAL_DOMAIN_PREDICATE, ELLIPTIC_PI_REAL_DOMAIN_PREDICATE,
    SpecialEllipticError, appell_f1, appell_f1_x_derivative, appell_f1_y_derivative, elliptic_e,
    elliptic_e_derivative, elliptic_f, elliptic_f_derivative, elliptic_pi, elliptic_pi_derivative,
    hypergeometric_2f1, hypergeometric_2f1_chain_derivative, hypergeometric_2f1_x_derivative,
};
use crate::{DomainCondition, Expr, ExprView};

fn symbol(name: &str) -> Expr {
    Expr::symbol(name)
}

fn rational_power(base: Expr, numerator: i64, denominator: i64) -> Expr {
    Expr::pow_rational(
        base,
        num_rational::BigRational::new(
            num_bigint::BigInt::from(numerator),
            num_bigint::BigInt::from(denominator),
        ),
    )
    .expect("valid exact rational power")
}

fn function_factor_arguments<'a>(expression: &'a Expr, name: &str) -> &'a [Expr] {
    let factors = match expression.view() {
        ExprView::Mul(factors) => factors,
        _ => panic!("expected a product containing {name}"),
    };
    factors
        .iter()
        .find_map(|factor| match factor.view() {
            ExprView::Function { function, args } if function.name() == name => Some(args),
            _ => None,
        })
        .unwrap_or_else(|| panic!("expected {name} factor in {expression}"))
}

fn assert_function_application(expression: &Expr, name: &str, expected: &[Expr]) {
    match expression.view() {
        ExprView::Function { function, args } => {
            assert_eq!(function.name(), name);
            assert_eq!(args, expected);
        }
        _ => panic!("expected {name} application, got {expression}"),
    }
}

#[test]
fn hypergeometric_2f1_derivative_is_exact_parameter_shift() {
    let a = symbol("a");
    let b = symbol("b");
    let c = symbol("c");
    let x = symbol("x");
    let arguments = [a.clone(), b.clone(), c.clone(), x.clone()];
    let derivative = hypergeometric_2f1_x_derivative(&arguments).expect("2F1 derivative");
    let shifted_arguments = [
        Expr::add([a.clone(), Expr::integer(1)]),
        Expr::add([b.clone(), Expr::integer(1)]),
        Expr::add([c.clone(), Expr::integer(1)]),
        x.clone(),
    ];
    let shifted = hypergeometric_2f1(&shifted_arguments).expect("shifted 2F1");
    let expected = Expr::mul([
        a,
        b,
        Expr::pow(c.clone(), -1).expect("symbolic c reciprocal"),
        shifted,
    ])
    .with_domain_condition(DomainCondition::NonZero(c.clone()))
    .with_domain_condition(DomainCondition::predicate(
        "symrs::math::hypergeometric_lower_parameters_regular",
        [c.clone()],
    ));

    assert_eq!(derivative, expected);
    assert!(
        derivative
            .domain_conditions()
            .contains(&DomainCondition::NonZero(c))
    );
    let chain =
        hypergeometric_2f1_chain_derivative(&arguments, symbol("dx")).expect("chain derivative");
    assert!(chain.to_string().contains("dx"));
}

#[test]
fn elliptic_amplitude_derivatives_have_exact_sqrt_factors() {
    let phi = symbol("phi");
    let modulus = symbol("k");
    let sine_squared = Expr::pow(Expr::apply("sin", [phi.clone()]), 2).expect("sin squared");
    let modulus_squared = Expr::pow(modulus.clone(), 2).expect("k squared");
    let radicand = Expr::add([
        Expr::integer(1),
        Expr::mul([Expr::integer(-1), modulus_squared, sine_squared.clone()]),
    ]);
    let elliptic_args = [phi.clone(), modulus.clone()];

    let f_derivative = elliptic_f_derivative(&elliptic_args, 0).expect("EllipticF amplitude");
    assert_eq!(
        f_derivative,
        rational_power(radicand.clone(), -1, 2).with_domain_condition(DomainCondition::predicate(
            ELLIPTIC_INTEGRAL_REAL_DOMAIN_PREDICATE,
            [phi.clone(), modulus.clone()],
        ),)
    );
    let e_derivative = elliptic_e_derivative(&elliptic_args, 0).expect("EllipticE amplitude");
    assert_eq!(
        e_derivative,
        rational_power(radicand.clone(), 1, 2).with_domain_condition(DomainCondition::predicate(
            ELLIPTIC_INTEGRAL_REAL_DOMAIN_PREDICATE,
            [phi.clone(), modulus.clone()],
        ),)
    );

    let characteristic = symbol("n");
    let pi_args = [characteristic.clone(), phi.clone(), modulus.clone()];
    let pi_derivative = elliptic_pi_derivative(&pi_args, 1).expect("EllipticPi amplitude");
    let characteristic_factor = Expr::add([
        Expr::integer(1),
        Expr::mul([Expr::integer(-1), characteristic.clone(), sine_squared]),
    ]);
    let expected_pi = Expr::mul([
        Expr::pow(characteristic_factor, -1).expect("Pi denominator reciprocal"),
        rational_power(radicand, -1, 2),
    ])
    .with_domain_condition(DomainCondition::predicate(
        ELLIPTIC_PI_REAL_DOMAIN_PREDICATE,
        [characteristic, phi, modulus],
    ));
    assert_eq!(pi_derivative, expected_pi);
}

#[test]
fn real_domain_conditions_are_attached_and_input_conditions_preserved() {
    let source_condition = DomainCondition::predicate("test::source", [symbol("u")]);
    let phi = symbol("phi").with_domain_condition(source_condition.clone());
    let modulus = symbol("k");
    let args = [phi.clone(), modulus.clone()];
    let f = elliptic_f(&args).expect("symbolic EllipticF");
    let e = elliptic_e(&args).expect("symbolic EllipticE");
    for value in [&f, &e] {
        assert!(value.domain_conditions().contains(&source_condition));
        assert!(
            value
                .domain_conditions()
                .contains(&DomainCondition::predicate(
                    ELLIPTIC_INTEGRAL_REAL_DOMAIN_PREDICATE,
                    [phi.clone(), modulus.clone()],
                ))
        );
    }
    let characteristic = symbol("n");
    let pi = elliptic_pi(&[characteristic.clone(), phi.clone(), modulus.clone()])
        .expect("symbolic EllipticPi");
    assert!(pi.domain_conditions().contains(&source_condition));
    assert!(pi.domain_conditions().contains(&DomainCondition::predicate(
        ELLIPTIC_PI_REAL_DOMAIN_PREDICATE,
        [characteristic, phi, modulus],
    )));

    let hyper = hypergeometric_2f1(&[symbol("a"), symbol("b"), symbol("c"), symbol("x")])
        .expect("symbolic 2F1");
    assert!(hyper.domain_conditions().iter().any(|condition| matches!(
        condition,
        DomainCondition::Predicate { name, args }
            if name.as_ref() == "symrs::math::hypergeometric_lower_parameters_regular"
                && args.as_ref() == [symbol("c")]
    )));
    assert!(hyper.domain_conditions().iter().any(|condition| matches!(
        condition,
        DomainCondition::Predicate { name, args }
            if name.as_ref() == "symrs::math::real_open_unit_interval"
                && args.as_ref() == [symbol("x")]
    )));
    let appell = appell_f1(&[
        symbol("a"),
        symbol("b1"),
        symbol("b2"),
        symbol("c"),
        symbol("x"),
        symbol("y"),
    ])
    .expect("symbolic AppellF1");
    assert!(appell.domain_conditions().iter().any(|condition| matches!(
        condition,
        DomainCondition::Predicate { name, args }
            if name.as_ref() == "symrs::math::real_open_unit_interval"
                && args.as_ref() == [symbol("y")]
    )));
}

#[test]
fn constructors_preserve_function_names_and_argument_order() {
    let elliptic_args = [symbol("phi"), symbol("k")];
    let elliptic_f_value = elliptic_f(&elliptic_args).expect("EllipticF constructor");
    let elliptic_e_value = elliptic_e(&elliptic_args).expect("EllipticE constructor");
    assert_function_application(&elliptic_f_value, "EllipticF", &elliptic_args);
    assert_function_application(&elliptic_e_value, "EllipticE", &elliptic_args);

    let pi_args = [symbol("n"), symbol("phi"), symbol("k")];
    let pi_value = elliptic_pi(&pi_args).expect("EllipticPi constructor");
    assert_function_application(&pi_value, "EllipticPi", &pi_args);

    let hypergeometric_args = [symbol("a"), symbol("b"), symbol("c"), symbol("x")];
    let hypergeometric_value = hypergeometric_2f1(&hypergeometric_args).expect("2F1 constructor");
    assert_function_application(
        &hypergeometric_value,
        "Hypergeometric2F1",
        &hypergeometric_args,
    );

    let appell_args = [
        symbol("a"),
        symbol("b1"),
        symbol("b2"),
        symbol("c"),
        symbol("x"),
        symbol("y"),
    ];
    let appell_value = appell_f1(&appell_args).expect("AppellF1 constructor");
    assert_function_application(&appell_value, "AppellF1", &appell_args);
}

#[test]
fn constructors_preserve_domain_conditions_from_arguments() {
    let phi = symbol("phi").with_domain_condition(DomainCondition::NonZero(symbol("phi")));
    let elliptic = elliptic_f(&[phi, symbol("k")]).expect("EllipticF with a constrained argument");
    assert!(
        elliptic
            .domain_conditions()
            .contains(&DomainCondition::NonZero(symbol("phi")))
    );

    let x = symbol("x").with_domain_condition(DomainCondition::NonZero(symbol("x")));
    let hypergeometric = hypergeometric_2f1(&[symbol("a"), symbol("b"), symbol("c"), x.clone()])
        .expect("2F1 with a constrained argument");
    assert!(
        hypergeometric
            .domain_conditions()
            .contains(&DomainCondition::NonZero(symbol("x")))
    );
    let derivative = hypergeometric_2f1_x_derivative(&[symbol("a"), symbol("b"), symbol("c"), x])
        .expect("2F1 derivative retains argument conditions");
    assert!(
        derivative
            .domain_conditions()
            .contains(&DomainCondition::NonZero(symbol("x")))
    );

    let y = symbol("y").with_domain_condition(DomainCondition::NonZero(symbol("y")));
    let appell = appell_f1(&[
        symbol("a"),
        symbol("b1"),
        symbol("b2"),
        symbol("c"),
        symbol("x"),
        y,
    ])
    .expect("AppellF1 with a constrained argument");
    assert!(
        appell
            .domain_conditions()
            .contains(&DomainCondition::NonZero(symbol("y")))
    );
}

#[test]
fn appell_f1_partials_use_standard_parameter_shifts() {
    let args = [
        symbol("a"),
        symbol("b1"),
        symbol("b2"),
        symbol("c"),
        symbol("x"),
        symbol("y"),
    ];
    let dx = appell_f1_x_derivative(&args).expect("AppellF1 x partial");
    let dy = appell_f1_y_derivative(&args).expect("AppellF1 y partial");
    let source = appell_f1(&args).expect("AppellF1 source");
    let shifted_x_value = appell_f1(&[
        Expr::add([symbol("a"), Expr::integer(1)]),
        Expr::add([symbol("b1"), Expr::integer(1)]),
        symbol("b2"),
        Expr::add([symbol("c"), Expr::integer(1)]),
        symbol("x"),
        symbol("y"),
    ])
    .expect("shifted x AppellF1");
    let expected_dx = Expr::mul([
        symbol("a"),
        symbol("b1"),
        Expr::pow(symbol("c"), -1).expect("c reciprocal"),
        shifted_x_value,
    ])
    .with_conditions(source.domain_conditions().iter().cloned());
    let shifted_y_value = appell_f1(&[
        Expr::add([symbol("a"), Expr::integer(1)]),
        symbol("b1"),
        Expr::add([symbol("b2"), Expr::integer(1)]),
        Expr::add([symbol("c"), Expr::integer(1)]),
        symbol("x"),
        symbol("y"),
    ])
    .expect("shifted y AppellF1");
    let expected_dy = Expr::mul([
        symbol("a"),
        symbol("b2"),
        Expr::pow(symbol("c"), -1).expect("c reciprocal"),
        shifted_y_value,
    ])
    .with_conditions(source.domain_conditions().iter().cloned());
    assert_eq!(dx, expected_dx);
    assert_eq!(dy, expected_dy);

    let shifted_x = function_factor_arguments(&dx, "AppellF1");
    assert_eq!(shifted_x[0], Expr::add([symbol("a"), Expr::integer(1)]));
    assert_eq!(shifted_x[1], Expr::add([symbol("b1"), Expr::integer(1)]));
    assert_eq!(shifted_x[2], symbol("b2"));
    assert_eq!(shifted_x[3], Expr::add([symbol("c"), Expr::integer(1)]));
    let shifted_y = function_factor_arguments(&dy, "AppellF1");
    assert_eq!(shifted_y[0], Expr::add([symbol("a"), Expr::integer(1)]));
    assert_eq!(shifted_y[1], symbol("b1"));
    assert_eq!(shifted_y[2], Expr::add([symbol("b2"), Expr::integer(1)]));
    assert_eq!(shifted_y[3], Expr::add([symbol("c"), Expr::integer(1)]));
    assert!(
        dx.domain_conditions()
            .contains(&DomainCondition::NonZero(symbol("c")))
    );
    assert!(
        dy.domain_conditions()
            .contains(&DomainCondition::NonZero(symbol("c")))
    );
}

#[test]
fn invalid_inputs_and_unsupported_operations_are_typed() {
    assert!(matches!(
        elliptic_f(&[symbol("phi"), Expr::integer(1)]),
        Err(SpecialEllipticError::ArgumentOutsideRealDomain {
            function: "EllipticF",
            argument: "k",
            ..
        })
    ));
    assert!(matches!(
        elliptic_pi(&[Expr::integer(1), symbol("phi"), symbol("k")]),
        Err(SpecialEllipticError::ArgumentOutsideRealDomain {
            function: "EllipticPi",
            argument: "n",
            ..
        })
    ));
    assert!(matches!(
        elliptic_f(&[symbol("phi")]),
        Err(SpecialEllipticError::InvalidArity {
            function: "EllipticF",
            expected: 2,
            actual: 1,
        })
    ));
    assert!(matches!(
        appell_f1(&[
            symbol("a"),
            symbol("b1"),
            symbol("b2"),
            symbol("c"),
            symbol("x")
        ]),
        Err(SpecialEllipticError::Unsupported {
            function: "AppellF1",
            feature: "an argument list with ambiguous arity",
        })
    ));
    assert!(matches!(
        elliptic_f_derivative(&[symbol("phi"), symbol("k")], 1),
        Err(SpecialEllipticError::Unsupported {
            function: "EllipticF",
            feature: "the parameter derivative with respect to k",
        })
    ));
    assert!(matches!(
        elliptic_pi_derivative(&[symbol("n"), symbol("phi"), symbol("k")], 0),
        Err(SpecialEllipticError::Unsupported {
            function: "EllipticPi",
            feature: "the parameter derivative with respect to n",
        })
    ));
    assert!(matches!(
        hypergeometric_2f1(&[symbol("a"), symbol("b"), Expr::integer(0), symbol("x")]),
        Err(SpecialEllipticError::ArgumentOutsideRealDomain {
            function: "Hypergeometric2F1",
            argument: "c",
            ..
        })
    ));
    assert!(matches!(
        hypergeometric_2f1(&[symbol("a"), symbol("b"), symbol("c"), Expr::integer(1)]),
        Err(SpecialEllipticError::ArgumentOutsideRealDomain {
            function: "Hypergeometric2F1",
            argument: "x",
            ..
        })
    ));
    assert!(matches!(
        appell_f1(&[
            symbol("a"),
            symbol("b1"),
            symbol("b2"),
            symbol("c"),
            symbol("x"),
            Expr::integer(-1),
        ]),
        Err(SpecialEllipticError::ArgumentOutsideRealDomain {
            function: "AppellF1",
            argument: "y",
            ..
        })
    ));
    assert!(matches!(
        appell_f1(&[
            symbol("a"),
            symbol("b1"),
            symbol("b2"),
            Expr::integer(-1),
            symbol("x"),
            symbol("y"),
        ]),
        Err(SpecialEllipticError::ArgumentOutsideRealDomain {
            function: "AppellF1",
            argument: "c",
            ..
        })
    ));
}
