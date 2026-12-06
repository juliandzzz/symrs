use super::*;

#[test]
fn differentiate_accepts_capitalized_active_function_heads() {
    let x = Expr::symbol("x");
    let variable = Symbol::new("x");
    for (source_name, active_name) in [
        ("Exp", "exp"),
        ("Log", "log"),
        ("Sin", "sin"),
        ("Cos", "cos"),
        ("Tan", "tan"),
        ("Cot", "cot"),
        ("Sec", "sec"),
        ("Csc", "csc"),
        ("Sinh", "sinh"),
        ("Cosh", "cosh"),
        ("Tanh", "tanh"),
        ("Coth", "coth"),
        ("Sech", "sech"),
        ("Csch", "csch"),
    ] {
        let source_head = Expr::apply(source_name, [x.clone()]);
        let active_head = Expr::apply(active_name, [x.clone()]);
        assert_eq!(
            differentiate(&source_head, &variable),
            differentiate(&active_head, &variable),
            "capitalized head {source_name} must reuse the {active_name} derivative"
        );
    }

    differentiate(&Expr::apply("ArcTanh", [x]), &variable)
        .expect("the principal-real inverse head remains differentiable");
}

#[test]
fn derivative_of_symbol_and_square_is_defined_at_zero() {
    let x = Symbol::new("x");
    let x_expr = Expr::symbol(x.name());

    let linear = differentiate(&x_expr, &x).expect("linear derivative");
    assert_eq!(linear.as_rational(), Some(&BigRational::one()));
    assert!(linear.domain_conditions().is_empty());
    assert_eq!(algebraic_value_at(&linear, &x, 0), BigRational::one());

    let square = power(x_expr.clone(), 2);
    let square_derivative = differentiate(&square, &x).expect("square derivative");
    assert!(square_derivative.domain_conditions().is_empty());
    assert_eq!(
        algebraic_value_at(&square_derivative, &x, 0),
        BigRational::zero()
    );
}

#[test]
fn sum_product_and_nested_power_rules_are_applied() {
    let x = Expr::symbol("x");
    let y = Expr::symbol("y");
    let variable = Symbol::new("x");

    let product = Expr::mul([x.clone(), y.clone()]);
    assert_eq!(
        differentiate(&product, &variable).expect("product derivative"),
        y
    );

    let sum = Expr::add([power(x.clone(), 3), Expr::mul([x.clone(), y.clone()])]);
    let expected_sum = Expr::add([
        Expr::mul([Expr::integer(3), power(x.clone(), 2)]),
        y.clone(),
    ]);
    assert_eq!(
        differentiate(&sum, &variable).expect("sum derivative"),
        expected_sum
    );

    let inner = Expr::add([x.clone(), y.clone()]);
    let nested_power = power(inner.clone(), 3);
    let expected_nested = Expr::mul([Expr::integer(3), power(inner, 2)]);
    assert_eq!(
        differentiate(&nested_power, &variable).expect("chain rule derivative"),
        expected_nested
    );
}

#[test]
fn elementary_function_rules_match_exact_single_variable_derivatives() {
    let symbol = Symbol::new("x");
    let x = Expr::symbol("x");
    let expected_log = power(x.clone(), -1).with_domain_condition(positive(x.clone()));

    for (function, expected) in [
        ("exp", Expr::apply("exp", [x.clone()])),
        ("log", expected_log),
        ("sin", Expr::apply("cos", [x.clone()])),
        (
            "cos",
            Expr::mul([Expr::integer(-1), Expr::apply("sin", [x.clone()])]),
        ),
    ] {
        let source = Expr::apply(function, [x.clone()]);
        assert_eq!(differentiate(&source, &symbol), Ok(expected));
    }
}

#[test]
fn chain_rules_handle_nested_functions_and_polynomial_arguments() {
    let symbol = Symbol::new("x");
    let x = Expr::symbol("x");

    let x_squared = power(x.clone(), 2);
    let exp_of_square = Expr::apply("exp", [x_squared.clone()]);
    let expected_exp_of_square = Expr::mul([Expr::integer(2), x.clone(), exp_of_square.clone()]);
    assert_eq!(
        differentiate(&exp_of_square, &symbol),
        Ok(expected_exp_of_square)
    );

    let positive_quadratic = Expr::add([Expr::integer(1), x_squared]);
    let log_of_quadratic = Expr::apply("log", [positive_quadratic.clone()]);
    let expected_log_of_quadratic = Expr::mul([
        Expr::integer(2),
        x.clone(),
        power(positive_quadratic.clone(), -1),
    ])
    .with_domain_condition(positive(positive_quadratic));
    assert_eq!(
        differentiate(&log_of_quadratic, &symbol),
        Ok(expected_log_of_quadratic)
    );

    let exp_x = Expr::apply("exp", [x.clone()]);
    let sin_of_exp = Expr::apply("sin", [exp_x.clone()]);
    assert_eq!(
        differentiate(&sin_of_exp, &symbol),
        Ok(Expr::mul([Expr::apply("cos", [exp_x.clone()]), exp_x,]))
    );

    let sin_x = Expr::apply("sin", [x.clone()]);
    let exp_of_sin = Expr::apply("exp", [sin_x.clone()]);
    assert_eq!(
        differentiate(&exp_of_sin, &symbol),
        Ok(Expr::mul([Expr::apply("cos", [x.clone()]), exp_of_sin,]))
    );

    let log_x = Expr::apply("log", [x.clone()]);
    let log_of_log = Expr::apply("log", [log_x.clone()]);
    let expected_nested_log = Expr::mul([
        power(x.clone(), -1).with_domain_condition(positive(x.clone())),
        power(log_x.clone(), -1).with_domain_condition(positive(log_x)),
    ]);
    assert_eq!(differentiate(&log_of_log, &symbol), Ok(expected_nested_log));
}

#[test]
fn sums_products_and_negative_function_powers_use_chain_rules() {
    let symbol = Symbol::new("x");
    let x = Expr::symbol("x");
    let exp_x = Expr::apply("exp", [x.clone()]);
    let sin_x = Expr::apply("sin", [x.clone()]);
    let cos_x = Expr::apply("cos", [x.clone()]);
    let log_argument = Expr::add([x.clone(), Expr::integer(2)]);
    let log_term = Expr::apply("log", [log_argument.clone()]);
    let source = Expr::add([
        Expr::mul([exp_x.clone(), sin_x.clone()]),
        Expr::mul([cos_x.clone(), log_term.clone()]),
    ]);
    let expected = Expr::add([
        Expr::mul([exp_x.clone(), sin_x.clone()]),
        Expr::mul([exp_x, cos_x.clone()]),
        Expr::mul([Expr::integer(-1), sin_x, log_term]),
        Expr::mul([cos_x, power(log_argument.clone(), -1)]),
    ])
    .with_domain_condition(positive(log_argument));
    assert_eq!(differentiate(&source, &symbol), Ok(expected));

    let sine = Expr::apply("sin", [x.clone()]);
    let negative_power = power(sine.clone(), -2);
    let expected_negative_power = Expr::mul([
        Expr::integer(-2),
        power(sine.clone(), -3),
        Expr::apply("cos", [x]),
    ]);
    let derivative = differentiate(&negative_power, &symbol).expect("negative power rule");
    assert_eq!(derivative, expected_negative_power);
    assert_eq!(
        derivative.domain_conditions(),
        negative_power.domain_conditions()
    );
}

#[test]
fn unrelated_variable_and_source_guards_are_preserved() {
    let x = Expr::symbol("x");
    let y_expr = Expr::symbol("y");
    let y = Symbol::new("y");

    let total_function = Expr::apply("sin", [x.clone()]);
    assert_eq!(differentiate(&total_function, &y), Ok(Expr::integer(0)));

    let logarithm = Expr::apply("log", [x.clone()]);
    assert_eq!(
        differentiate(&logarithm, &y),
        Ok(Expr::integer(0).with_domain_condition(positive(x)))
    );

    let source_guard = DomainCondition::predicate("test::opaque_domain", [y_expr.clone()]);
    let guarded_source = Expr::apply("exp", [y_expr]).with_domain_condition(source_guard.clone());
    let derivative =
        differentiate(&guarded_source, &Symbol::new("x")).expect("guarded zero derivative");
    assert_eq!(
        derivative,
        Expr::integer(0).with_domain_condition(source_guard)
    );
}

#[test]
fn inverse_function_derivatives_use_the_correct_denominators_and_domains() {
    let variable = Symbol::new("x");
    let x = Expr::symbol("x");
    let one_plus_square = Expr::add([Expr::integer(1), power(x.clone(), 2)]);
    let inverse_one_plus_square = power(one_plus_square.clone(), -1);

    assert_eq!(
        differentiate(&Expr::arctan(x.clone()), &variable),
        Ok(inverse_one_plus_square.clone())
    );
    assert_eq!(
        differentiate(&Expr::arccot(x.clone()), &variable),
        Ok(Expr::mul([
            Expr::integer(-1),
            inverse_one_plus_square.clone(),
        ]))
    );
    assert!(
        inverse_one_plus_square
            .domain_conditions()
            .contains(&DomainCondition::NonZero(one_plus_square))
    );

    let one_minus_square = Expr::add([
        Expr::integer(1),
        Expr::mul([Expr::integer(-1), power(x.clone(), 2)]),
    ]);
    let inverse_one_minus_square = power(one_minus_square.clone(), -1);
    assert_eq!(
        differentiate(&Expr::arctanh(x.clone()), &variable),
        Ok(inverse_one_minus_square
            .clone()
            .with_domain_condition(open_unit_interval(x.clone())))
    );
    assert_eq!(
        differentiate(&Expr::arccoth(x.clone()), &variable),
        Ok(inverse_one_minus_square
            .clone()
            .with_domain_condition(outside_closed_unit_interval(x.clone())))
    );
    assert!(
        inverse_one_minus_square
            .domain_conditions()
            .contains(&DomainCondition::NonZero(one_minus_square))
    );

    let unrelated = differentiate(&Expr::arctanh(x.clone()), &Symbol::new("y"))
        .expect("constant derivative retains its function domain");
    assert_eq!(
        unrelated,
        Expr::integer(0).with_domain_condition(open_unit_interval(x))
    );
}

#[test]
fn inverse_function_chain_rules_compose_and_preserve_branch_guards() {
    let x = Expr::symbol("x");
    let y = Expr::symbol("y");
    let variable = Symbol::new("x");
    let argument = Expr::add([power(x.clone(), 2), y]);
    let argument_derivative = Expr::mul([Expr::integer(2), x.clone()]);
    let square = power(argument.clone(), 2);
    let tangent_denominator = Expr::add([Expr::integer(1), square.clone()]);
    let hyperbolic_denominator =
        Expr::add([Expr::integer(1), Expr::mul([Expr::integer(-1), square])]);

    let arctan_derivative =
        differentiate(&Expr::arctan(argument.clone()), &variable).expect("ArcTan chain rule");
    assert_eq!(
        arctan_derivative,
        Expr::mul([argument_derivative.clone(), power(tangent_denominator, -1),])
    );

    let arccot_derivative =
        differentiate(&Expr::arccot(argument.clone()), &variable).expect("ArcCot chain rule");
    assert_eq!(
        arccot_derivative,
        Expr::mul([
            Expr::integer(-1),
            argument_derivative.clone(),
            power(
                Expr::add([Expr::integer(1), power(argument.clone(), 2),]),
                -1,
            ),
        ])
    );

    let arctanh_derivative =
        differentiate(&Expr::arctanh(argument.clone()), &variable).expect("ArcTanh chain rule");
    assert_eq!(
        arctanh_derivative,
        Expr::mul([
            argument_derivative.clone(),
            power(hyperbolic_denominator.clone(), -1),
        ])
        .with_domain_condition(open_unit_interval(argument.clone()))
    );

    let arccoth_derivative =
        differentiate(&Expr::arccoth(argument.clone()), &variable).expect("ArcCoth chain rule");
    assert_eq!(
        arccoth_derivative,
        Expr::mul([argument_derivative, power(hyperbolic_denominator, -1),])
            .with_domain_condition(outside_closed_unit_interval(argument))
    );
}

#[test]
fn negative_power_derivative_retains_only_the_source_guard() {
    let x = Expr::symbol("x");
    let variable = Symbol::new("x");
    let source = power(x.clone(), -1);

    let derivative = differentiate(&source, &variable).expect("inverse derivative");
    let expected = Expr::mul([Expr::integer(-1), power(x, -2)]);

    assert_eq!(derivative, expected);
    assert_eq!(derivative.domain_conditions(), source.domain_conditions());
}
