use super::*;

fn symbol(name: &str) -> Expr {
    Expr::symbol(name)
}

fn negative(expression: Expr) -> Expr {
    Expr::mul([Expr::integer(-1), expression])
}

fn predicate_is_present(expression: &Expr, name: &str, arguments: &[Expr]) -> bool {
    expression
        .domain_conditions()
        .iter()
        .any(|condition| match condition {
            DomainCondition::Predicate {
                name: actual_name,
                args,
            } => actual_name.as_ref() == name && args.as_ref() == arguments,
            DomainCondition::NonZero(_) => false,
        })
}

fn function_args<'a>(expression: &'a Expr, expected_name: &str) -> &'a [Expr] {
    match expression.view() {
        crate::ExprView::Function { function, args } => {
            assert_eq!(function.name(), expected_name);
            args
        }
        _ => panic!("expected {expected_name} function head, got {expression}"),
    }
}

#[test]
fn bessel_derivative_and_three_term_formula_helpers_are_exact_exprs() {
    let x = symbol("x");
    let j_previous = bessel_j(2, x.clone()).expect("J previous order");
    let j_next = bessel_j(4, x.clone()).expect("J next order");
    assert_eq!(
        bessel_j_derivative(3, x.clone()).expect("J derivative"),
        Expr::mul([
            Expr::rational(1, 2).expect("half"),
            Expr::add([j_previous, negative(j_next)]),
        ])
    );

    let i_previous = bessel_i(2, x.clone()).expect("I previous order");
    let i_next = bessel_i(4, x.clone()).expect("I next order");
    assert_eq!(
        bessel_i_derivative(3, x.clone()).expect("I derivative"),
        Expr::mul([
            Expr::rational(1, 2).expect("half"),
            Expr::add([i_previous, i_next]),
        ])
    );

    let y_previous = bessel_y(2, x.clone()).expect("Y previous order");
    let y_next = bessel_y(4, x.clone()).expect("Y next order");
    assert_eq!(
        bessel_y_derivative(3, x.clone()).expect("Y derivative"),
        Expr::mul([
            Expr::rational(1, 2).expect("half"),
            Expr::add([y_previous, negative(y_next)]),
        ])
    );

    let k_previous = bessel_k(2, x.clone()).expect("K previous order");
    let k_next = bessel_k(4, x.clone()).expect("K next order");
    assert_eq!(
        bessel_k_derivative(3, x.clone()).expect("K derivative"),
        Expr::mul([
            Expr::rational(-1, 2).expect("negative half"),
            Expr::add([k_previous, k_next]),
        ])
    );

    let inverse = Expr::pow(x.clone(), BigInt::from(-1)).expect("x inverse");
    assert_eq!(
        bessel_j_recurrence_rhs(3, x.clone()).expect("J recurrence"),
        Expr::mul([
            Expr::integer(6),
            inverse.clone(),
            bessel_j(3, x.clone()).unwrap()
        ])
    );
    assert_eq!(
        bessel_i_recurrence_rhs(3, x.clone()).expect("I recurrence"),
        Expr::mul([
            Expr::integer(6),
            inverse.clone(),
            bessel_i(3, x.clone()).unwrap()
        ])
    );
    assert_eq!(
        bessel_y_recurrence_rhs(3, x.clone()).expect("Y recurrence"),
        Expr::mul([Expr::integer(6), inverse, bessel_y(3, x).unwrap()])
    );

    let x = symbol("x");
    let inverse = Expr::pow(x.clone(), BigInt::from(-1)).expect("x inverse");
    assert_eq!(
        bessel_k_recurrence_rhs(3, x.clone()).expect("K recurrence"),
        Expr::mul([Expr::integer(-6), inverse, bessel_k(3, x).unwrap(),])
    );
}

#[test]
fn bessel_negative_orders_normalize_with_exact_parity() {
    let x = symbol("x");
    assert_eq!(
        bessel_j(-3, x.clone()).expect("negative J order"),
        negative(bessel_j(3, x.clone()).expect("positive J order"))
    );
    assert_eq!(
        bessel_i(-3, x.clone()).expect("negative I order"),
        bessel_i(3, x.clone()).expect("positive I order")
    );
    assert_eq!(
        bessel_y(-3, x.clone()).expect("negative Y order"),
        negative(bessel_y(3, x).expect("positive Y order"))
    );
    assert_eq!(
        bessel_k(-3, symbol("x")).expect("negative K order"),
        bessel_k(3, symbol("x")).expect("positive K order")
    );
}

#[test]
fn bessel_real_domains_and_resource_limits_are_typed() {
    let x = symbol("x");
    let y = bessel_y(0, x.clone()).expect("symbolic Y");
    assert!(predicate_is_present(
        &y,
        REAL_POSITIVE_DOMAIN_PREDICATE,
        std::slice::from_ref(&x)
    ));
    let k = bessel_k(0, x.clone()).expect("symbolic K");
    assert!(predicate_is_present(
        &k,
        REAL_POSITIVE_DOMAIN_PREDICATE,
        std::slice::from_ref(&x)
    ));
    assert!(matches!(
        bessel_y(0, Expr::integer(0)),
        Err(BesselError::ArgumentOutsideRealDomain { .. })
    ));
    assert!(matches!(
        bessel_y(1, Expr::integer(-1)),
        Err(BesselError::ArgumentOutsideRealDomain { .. })
    ));
    assert!(matches!(
        bessel_k(0, Expr::integer(0)),
        Err(BesselError::ArgumentOutsideRealDomain { .. })
    ));
    assert!(matches!(
        bessel_k(1, Expr::integer(-1)),
        Err(BesselError::ArgumentOutsideRealDomain { .. })
    ));
    assert!(matches!(
        bessel_j_recurrence_rhs(1, Expr::integer(0)),
        Err(BesselError::ArgumentMustBeNonzero { .. })
    ));
    assert!(matches!(
        bessel_j(MAX_BESSEL_ORDER as i32 + 1, symbol("x")),
        Err(BesselError::ResourceLimit {
            resource: BesselResource::OrderMagnitude,
            ..
        })
    ));
    assert!(matches!(
        bessel_j_derivative(MAX_BESSEL_ORDER as i32, symbol("x")),
        Err(BesselError::ResourceLimit {
            resource: BesselResource::OrderMagnitude,
            ..
        })
    ));

    let large = Expr::add(
        (0..=MAX_SPECIAL_FUNCTION_EXPRESSION_NODES)
            .map(|index| Expr::symbol(format!("node_{index}"))),
    );
    assert!(matches!(
        bessel_j(0, large),
        Err(BesselError::ResourceLimit {
            resource: BesselResource::ExpressionNodes,
            ..
        })
    ));
}

#[test]
fn hypergeometric_head_preserves_exact_parameter_layout_and_domain() {
    let a = symbol("a");
    let b = symbol("b");
    let x = symbol("x");
    let value = hypergeometric_pfq(
        std::slice::from_ref(&a),
        std::slice::from_ref(&b),
        x.clone(),
    )
    .expect("1F1 head");
    let args = function_args(&value, "HypergeometricPFQ");
    assert_eq!(args.len(), 5);
    assert_eq!(args[0], Expr::integer(1));
    assert_eq!(args[1], Expr::integer(1));
    assert_eq!(args[2], a);
    assert_eq!(args[3], b);
    assert_eq!(args[4], x);
    assert!(predicate_is_present(
        &value,
        HYPERGEOMETRIC_LOWER_PARAMETERS_DOMAIN_PREDICATE,
        &[symbol("b")]
    ));

    let c = symbol("c");
    let half = Expr::rational(1, 2).expect("half argument");
    let two_f_one =
        hypergeometric_pfq(&[symbol("a"), c], &[symbol("b")], half).expect("2F1 inside unit disk");
    assert!(predicate_is_present(
        &two_f_one,
        HYPERGEOMETRIC_LOWER_PARAMETERS_DOMAIN_PREDICATE,
        &[symbol("b")]
    ));

    let symbolic_argument = symbol("z");
    let two_f_one_symbolic = hypergeometric_pfq(
        &[symbol("a"), symbol("c")],
        &[symbol("b")],
        symbolic_argument.clone(),
    )
    .expect("symbolic 2F1");
    assert!(predicate_is_present(
        &two_f_one_symbolic,
        REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE,
        std::slice::from_ref(&symbolic_argument)
    ));

    let two_f_one_derivative = hypergeometric_pfq_derivative(
        &[symbol("a"), symbol("c")],
        &[symbol("b")],
        symbolic_argument.clone(),
    )
    .expect("symbolic 2F1 derivative");
    assert!(predicate_is_present(
        &two_f_one_derivative,
        HYPERGEOMETRIC_LOWER_PARAMETERS_DOMAIN_PREDICATE,
        &[symbol("b")]
    ));
    assert!(predicate_is_present(
        &two_f_one_derivative,
        REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE,
        std::slice::from_ref(&symbolic_argument)
    ));
}

#[test]
fn hypergeometric_derivative_is_exact_parameter_shift() {
    let a = symbol("a");
    let b = symbol("b");
    let x = symbol("x");
    let derivative = hypergeometric_pfq_derivative(
        std::slice::from_ref(&a),
        std::slice::from_ref(&b),
        x.clone(),
    )
    .expect("1F1 derivative");
    let shifted_upper = Expr::add([a.clone(), Expr::integer(1)]);
    let shifted_lower = Expr::add([b.clone(), Expr::integer(1)]);
    let shifted = hypergeometric_pfq(
        std::slice::from_ref(&shifted_upper),
        std::slice::from_ref(&shifted_lower),
        x.clone(),
    )
    .expect("shifted 1F1");
    let coefficient = Expr::mul([
        a,
        Expr::pow(b.clone(), BigInt::from(-1)).expect("lower reciprocal"),
    ]);
    let expected = Expr::mul([coefficient, shifted]).with_domain_condition(
        DomainCondition::predicate(HYPERGEOMETRIC_LOWER_PARAMETERS_DOMAIN_PREDICATE, [b]),
    );
    assert_eq!(derivative, expected);
}

#[test]
fn hypergeometric_unsupported_poles_and_resource_errors_are_explicit() {
    assert!(matches!(
        hypergeometric_pfq(&[symbol("a")], &[Expr::integer(0)], symbol("x")),
        Err(HypergeometricError::LowerParameterPole { index: 0, .. })
    ));
    assert!(matches!(
        hypergeometric_pfq(&[symbol("a")], &[Expr::integer(-2)], symbol("x")),
        Err(HypergeometricError::LowerParameterPole { index: 0, .. })
    ));
    assert!(matches!(
        hypergeometric_pfq(&[symbol("a"), symbol("c")], &[], symbol("x")),
        Err(HypergeometricError::UnsupportedConvergenceClass {
            upper_count: 2,
            lower_count: 0,
        })
    ));
    assert!(matches!(
        hypergeometric_pfq(
            &[symbol("a"), symbol("c")],
            &[symbol("b")],
            Expr::integer(1)
        ),
        Err(HypergeometricError::ArgumentOutsideUnitDisk { .. })
    ));

    let too_many = (0..=MAX_HYPERGEOMETRIC_PARAMETER_COUNT)
        .map(|index| symbol(&format!("a{index}")))
        .collect::<Vec<_>>();
    assert!(matches!(
        hypergeometric_pfq(&too_many, &[], symbol("x")),
        Err(HypergeometricError::ResourceLimit {
            resource: HypergeometricResource::UpperParameters,
            ..
        })
    ));

    let large = Expr::add(
        (0..=MAX_SPECIAL_FUNCTION_EXPRESSION_NODES)
            .map(|index| Expr::symbol(format!("parameter_{index}"))),
    );
    assert!(matches!(
        hypergeometric_pfq(&[large], &[], symbol("x")),
        Err(HypergeometricError::ResourceLimit {
            resource: HypergeometricResource::ExpressionNodes,
            ..
        })
    ));
}

#[test]
fn sympy_probe_outputs_exact_formula_expressions() {
    let x = symbol("x");
    println!(
        "SYMPY_PROBE\tj_derivative\t{}",
        bessel_j_derivative(3, x.clone()).expect("J derivative probe")
    );
    println!(
        "SYMPY_PROBE\tj_recurrence_rhs\t{}",
        bessel_j_recurrence_rhs(3, x.clone()).expect("J recurrence probe")
    );
    println!(
        "SYMPY_PROBE\tj_negative\t{}",
        bessel_j(-3, x.clone()).expect("negative J probe")
    );
    println!(
        "SYMPY_PROBE\ti_derivative\t{}",
        bessel_i_derivative(3, x.clone()).expect("I derivative probe")
    );
    println!(
        "SYMPY_PROBE\ti_recurrence_rhs\t{}",
        bessel_i_recurrence_rhs(3, x.clone()).expect("I recurrence probe")
    );
    println!(
        "SYMPY_PROBE\ti_negative\t{}",
        bessel_i(-3, x.clone()).expect("negative I probe")
    );
    println!(
        "SYMPY_PROBE\ty_derivative\t{}",
        bessel_y_derivative(3, x.clone()).expect("Y derivative probe")
    );
    println!(
        "SYMPY_PROBE\ty_recurrence_rhs\t{}",
        bessel_y_recurrence_rhs(3, x.clone()).expect("Y recurrence probe")
    );
    println!(
        "SYMPY_PROBE\ty_negative\t{}",
        bessel_y(-3, x.clone()).expect("negative Y probe")
    );
    println!(
        "SYMPY_PROBE\tk_derivative\t{}",
        bessel_k_derivative(3, x.clone()).expect("K derivative probe")
    );
    println!(
        "SYMPY_PROBE\tk_recurrence_rhs\t{}",
        bessel_k_recurrence_rhs(3, x.clone()).expect("K recurrence probe")
    );
    println!(
        "SYMPY_PROBE\tk_negative\t{}",
        bessel_k(-3, x.clone()).expect("negative K probe")
    );

    let a = symbol("a");
    let b = symbol("b");
    let one_f_one = hypergeometric_pfq(
        std::slice::from_ref(&a),
        std::slice::from_ref(&b),
        x.clone(),
    )
    .expect("1F1 probe");
    let one_f_one_derivative = hypergeometric_pfq_derivative(
        std::slice::from_ref(&a),
        std::slice::from_ref(&b),
        x.clone(),
    )
    .expect("1F1 derivative probe");
    println!("SYMPY_PROBE\thyper_1f1_value\t{one_f_one}");
    println!("SYMPY_PROBE\thyper_1f1_derivative\t{one_f_one_derivative}");

    let c = symbol("c");
    let two_f_one = hypergeometric_pfq(&[a.clone(), c], std::slice::from_ref(&b), x.clone())
        .expect("2F1 probe");
    let two_f_one_derivative =
        hypergeometric_pfq_derivative(&[a, symbol("c")], std::slice::from_ref(&b), x)
            .expect("2F1 derivative probe");
    println!("SYMPY_PROBE\thyper_2f1_value\t{two_f_one}");
    println!("SYMPY_PROBE\thyper_2f1_derivative\t{two_f_one_derivative}");
}
