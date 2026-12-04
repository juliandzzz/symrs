use super::*;

fn symbol(name: &str) -> Expr {
    Expr::symbol(name)
}

#[test]
fn automatic_normal_forms_find_pythagorean_and_double_angle_reductions() {
    let mixed_case = Expr::add([
        square(function("Sin", symbol("z"))).unwrap(),
        square(function("cos", symbol("z"))).unwrap(),
    ]);
    assert_eq!(trigsimp(&mixed_case), Expr::integer(1));

    let x = symbol("x");
    let sin = function("sin", x.clone());
    let cos = function("cos", x.clone());
    let sin_sq = square(sin.clone()).unwrap();
    let cos_sq = square(cos.clone()).unwrap();
    let twice_x = Expr::mul([Expr::integer(2), x]);
    assert_eq!(
        trigsimp(&Expr::add([sin_sq.clone(), cos_sq.clone()])),
        Expr::integer(1)
    );
    assert_eq!(
        trigsimp(&subtract(cos_sq, sin_sq)),
        function("cos", twice_x.clone())
    );
    assert_eq!(
        trigsimp(&Expr::mul([Expr::integer(2), sin.clone(), cos.clone()])),
        function("sin", twice_x.clone())
    );
    let product = Expr::mul([sin, cos]);
    let half_angle = Expr::mul([Expr::rational(1, 2).unwrap(), function("sin", twice_x)]);
    assert_eq!(trigsimp(&product), half_angle);
    assert_eq!(trigsimp(&half_angle), half_angle);
}

#[test]
fn automatic_normal_forms_use_product_to_sum_only_when_cheaper() {
    let x = symbol("x");
    let y = symbol("y");
    let sin_product = Expr::mul([function("sin", x.clone()), function("sin", y.clone())]);
    assert_eq!(trigsimp(&sin_product), sin_product);
    let cos_product = Expr::mul([function("cos", x.clone()), function("cos", y.clone())]);
    let condition = DomainCondition::NonZero(y.clone());
    let source = Expr::add([sin_product, cos_product]).with_domain_condition(condition.clone());
    let target = function("cos", subtract(x, y)).with_domain_condition(condition);
    assert_eq!(trigsimp(&source), target);
}

#[test]
fn automatic_trig_rebuild_keeps_an_expression_with_undefined_denominator() {
    let x = symbol("x");
    let sin_sq = square(function("sin", x.clone())).unwrap();
    let cos_sq = square(function("cos", x)).unwrap();
    let source = reciprocal(Expr::add([sin_sq, cos_sq, Expr::integer(-1)])).unwrap();
    assert_eq!(trigsimp(&source), source);
}

fn function_power(name: &str, argument: Expr) -> Expr {
    Expr::pow(function(name, argument), BigInt::from(2)).expect("nonnegative square is defined")
}

fn expected_quotient(numerator: Expr, denominator: Expr) -> Expr {
    Expr::mul([
        numerator,
        Expr::pow(denominator, BigInt::from(-1)).expect("symbolic denominator is guarded"),
    ])
}

#[test]
fn pythagorean_reductions_are_exact_and_add_tangent_pole_guards() {
    let x = symbol("x");
    let trig = Expr::add([
        function_power("sin", x.clone()),
        function_power("cos", x.clone()),
    ]);
    let trig_result = trig_identity(&trig, TrigIdentityGoal::PythagoreanReduction)
        .expect("Pythagorean identity is in the table");
    assert_eq!(trig_result.expression, Expr::integer(1));
    assert_eq!(trig_result.rewrites, 1);

    let tangent = Expr::add([Expr::integer(1), function_power("tan", x.clone())]);
    let tangent_result = trig_identity(&tangent, TrigIdentityGoal::PythagoreanReduction)
        .expect("tangent Pythagorean identity is in the table");
    let cosine = function("cos", x.clone());
    let expected = Expr::pow(cosine.clone(), BigInt::from(-2))
        .expect("cosine reciprocal square has a nonzero guard");
    assert_eq!(tangent_result.expression, expected);
    assert_eq!(tangent_result.added_domain_conditions, 1);
    assert!(
        tangent_result
            .expression
            .domain_conditions()
            .contains(&DomainCondition::NonZero(cosine))
    );

    let hyperbolic = Expr::add([
        function_power("cosh", x.clone()),
        Expr::mul([Expr::integer(-1), function_power("sinh", x.clone())]),
    ]);
    let hyperbolic_result = trig_identity(&hyperbolic, TrigIdentityGoal::PythagoreanReduction)
        .expect("hyperbolic Pythagorean identity is in the table");
    assert_eq!(hyperbolic_result.expression, Expr::integer(1));

    let cotangent = Expr::add([Expr::integer(1), function_power("cot", x.clone())]);
    let cotangent_result = trig_identity(&cotangent, TrigIdentityGoal::PythagoreanReduction)
        .expect("cotangent Pythagorean identity is in the table");
    let sine = function("sin", x);
    assert_eq!(
        cotangent_result.expression,
        Expr::pow(sine.clone(), BigInt::from(-2)).expect("sine reciprocal square retains a guard")
    );
    assert!(
        cotangent_result
            .expression
            .domain_conditions()
            .contains(&DomainCondition::NonZero(sine))
    );
}

#[test]
fn addition_expansion_matches_real_angle_formulas_and_preserves_guards() {
    let x = symbol("x");
    let y = symbol("y");
    let angle = Expr::add([x.clone(), y.clone()]);
    let source_guard = DomainCondition::predicate("client::assumption", [x.clone()]);
    let sine_source = function("sin", angle.clone()).with_domain_condition(source_guard.clone());
    let sine_result = trig_identity(&sine_source, TrigIdentityGoal::AdditionExpansion)
        .expect("sine addition formula is in the table");
    let sine_expected = Expr::add([
        Expr::mul([function("sin", x.clone()), function("cos", y.clone())]),
        Expr::mul([function("cos", x.clone()), function("sin", y.clone())]),
    ])
    .with_domain_condition(source_guard.clone());
    assert_eq!(sine_result.expression, sine_expected);
    assert_eq!(sine_result.added_domain_conditions, 0);
    let reversed_source = function("sin", Expr::add([y.clone(), x.clone()]))
        .with_domain_condition(source_guard.clone());
    let reversed_result = trig_identity(&reversed_source, TrigIdentityGoal::AdditionExpansion)
        .expect("canonical term ordering is deterministic");
    assert_eq!(reversed_result.expression, sine_result.expression);

    let angle_three = Expr::add([x.clone(), y.clone(), symbol("z")]);
    let ExprView::Add(terms) = angle_three.view() else {
        panic!("three distinct symbols remain an exact sum");
    };
    let first = terms[0].clone();
    let second = terms[1].clone();
    let third = terms[2].clone();
    let sine_first_two = Expr::add([
        Expr::mul([
            function("sin", first.clone()),
            function("cos", second.clone()),
        ]),
        Expr::mul([
            function("cos", first.clone()),
            function("sin", second.clone()),
        ]),
    ]);
    let cosine_first_two = Expr::add([
        Expr::mul([
            function("cos", first.clone()),
            function("cos", second.clone()),
        ]),
        Expr::mul([
            Expr::integer(-1),
            function("sin", first),
            function("sin", second),
        ]),
    ]);
    let expected_three_term_sine = Expr::add([
        Expr::mul([sine_first_two, function("cos", third.clone())]),
        Expr::mul([cosine_first_two, function("sin", third)]),
    ]);
    let three_term_result = trig_identity(
        &function("sin", angle_three),
        TrigIdentityGoal::AdditionExpansion,
    )
    .expect("three-term addition is expanded by the fixed recurrence");
    assert_eq!(three_term_result.expression, expected_three_term_sine);

    let tan_result = trig_identity(
        &function("tan", angle.clone()),
        TrigIdentityGoal::AdditionExpansion,
    )
    .expect("tangent addition formula is in the table");
    let numerator = Expr::add([
        Expr::mul([function("sin", x.clone()), function("cos", y.clone())]),
        Expr::mul([function("cos", x.clone()), function("sin", y.clone())]),
    ]);
    let denominator = Expr::add([
        Expr::mul([function("cos", x.clone()), function("cos", y.clone())]),
        Expr::mul([
            Expr::integer(-1),
            function("sin", x.clone()),
            function("sin", y.clone()),
        ]),
    ]);
    assert_eq!(
        tan_result.expression,
        expected_quotient(numerator.clone(), denominator.clone())
            .with_domain_condition(DomainCondition::NonZero(function("cos", angle.clone())))
    );
    assert!(
        tan_result
            .expression
            .domain_conditions()
            .contains(&DomainCondition::NonZero(function("cos", angle.clone())))
    );
    assert!(
        tan_result
            .expression
            .domain_conditions()
            .contains(&DomainCondition::NonZero(denominator.clone()))
    );
    assert_eq!(tan_result.added_domain_conditions, 2);

    let cot_result = trig_identity(
        &function("cot", angle.clone()),
        TrigIdentityGoal::AdditionExpansion,
    )
    .expect("cotangent addition formula is in the table");
    assert_eq!(
        cot_result.expression,
        expected_quotient(denominator, numerator)
            .with_domain_condition(DomainCondition::NonZero(function("sin", angle.clone())))
    );
    assert!(
        cot_result
            .expression
            .domain_conditions()
            .contains(&DomainCondition::NonZero(function("sin", angle.clone())))
    );
    assert_eq!(cot_result.added_domain_conditions, 2);

    let hyperbolic_sine = Expr::add([
        Expr::mul([function("sinh", x.clone()), function("cosh", y.clone())]),
        Expr::mul([function("cosh", x.clone()), function("sinh", y.clone())]),
    ]);
    let hyperbolic_cosine = Expr::add([
        Expr::mul([function("cosh", x.clone()), function("cosh", y.clone())]),
        Expr::mul([function("sinh", x.clone()), function("sinh", y.clone())]),
    ]);
    let sinh_result = trig_identity(
        &function("sinh", Expr::add([x.clone(), y.clone()])),
        TrigIdentityGoal::AdditionExpansion,
    )
    .expect("hyperbolic sine addition formula is in the table");
    assert_eq!(sinh_result.expression, hyperbolic_sine);
    let cosh_result = trig_identity(
        &function("cosh", Expr::add([x.clone(), y.clone()])),
        TrigIdentityGoal::AdditionExpansion,
    )
    .expect("hyperbolic cosine addition formula is in the table");
    assert_eq!(cosh_result.expression, hyperbolic_cosine);
    let tanh_result = trig_identity(
        &function("tanh", Expr::add([x.clone(), y.clone()])),
        TrigIdentityGoal::AdditionExpansion,
    )
    .expect("hyperbolic tangent addition formula is in the table");
    assert_eq!(tanh_result.rewrites, 1);
    assert_eq!(
        tanh_result.expression,
        expected_quotient(hyperbolic_sine, hyperbolic_cosine.clone())
    );
    assert!(
        tanh_result
            .expression
            .domain_conditions()
            .contains(&DomainCondition::NonZero(hyperbolic_cosine))
    );
}

#[test]
fn double_angle_expansion_avoids_tangent_of_the_half_angle() {
    let x = symbol("x");
    let doubled = Expr::mul([Expr::integer(2), x.clone()]);
    let result = trig_identity(
        &function("tan", doubled.clone()),
        TrigIdentityGoal::DoubleAngleExpansion,
    )
    .expect("tangent double-angle formula is in the table");
    let sine = function("sin", x.clone());
    let cosine = function("cos", x.clone());
    let numerator = Expr::mul([Expr::integer(2), sine.clone(), cosine.clone()]);
    let denominator = Expr::add([
        Expr::pow(cosine, BigInt::from(2)).expect("square is defined"),
        Expr::mul([
            Expr::integer(-1),
            Expr::pow(sine, BigInt::from(2)).expect("square is defined"),
        ]),
    ]);
    assert_eq!(
        result.expression,
        expected_quotient(numerator, denominator)
            .with_domain_condition(DomainCondition::NonZero(function("cos", doubled.clone())))
    );
    assert!(
        result
            .expression
            .domain_conditions()
            .contains(&DomainCondition::NonZero(function("cos", doubled)))
    );
    let mut has_half_angle_tan = false;
    result.expression.visit_unique(|node| {
        if let Some((name, argument)) = unary_function(node)
            && name == "tan"
            && argument == &x
        {
            has_half_angle_tan = true;
        }
    });
    assert!(!has_half_angle_tan);

    let doubled = Expr::mul([Expr::integer(2), x.clone()]);
    let sin_x = function("sin", x.clone());
    let cos_x = function("cos", x.clone());
    let sin_square = Expr::pow(sin_x.clone(), BigInt::from(2)).expect("square is defined");
    let cos_square = Expr::pow(cos_x.clone(), BigInt::from(2)).expect("square is defined");
    let cosine_result = trig_identity(
        &function("cos", doubled.clone()),
        TrigIdentityGoal::DoubleAngleExpansion,
    )
    .expect("cosine double-angle formula is in the table");
    assert_eq!(
        cosine_result.expression,
        subtract(cos_square.clone(), sin_square.clone())
    );

    let sinh_x = function("sinh", x.clone());
    let cosh_x = function("cosh", x.clone());
    let sinh_result = trig_identity(
        &function("sinh", doubled.clone()),
        TrigIdentityGoal::DoubleAngleExpansion,
    )
    .expect("hyperbolic sine double-angle formula is in the table");
    assert_eq!(
        sinh_result.expression,
        Expr::mul([Expr::integer(2), sinh_x.clone(), cosh_x.clone()])
    );
    let cosh_result = trig_identity(
        &function("cosh", doubled.clone()),
        TrigIdentityGoal::DoubleAngleExpansion,
    )
    .expect("hyperbolic cosine double-angle formula is in the table");
    assert_eq!(
        cosh_result.expression,
        Expr::add([
            Expr::pow(cosh_x.clone(), BigInt::from(2)).expect("square is defined"),
            Expr::pow(sinh_x.clone(), BigInt::from(2)).expect("square is defined"),
        ])
    );

    let cot_result = trig_identity(
        &function("cot", doubled.clone()),
        TrigIdentityGoal::DoubleAngleExpansion,
    )
    .expect("cotangent double-angle formula is in the table");
    let sin_double = Expr::mul([Expr::integer(2), sin_x.clone(), cos_x.clone()]);
    assert_eq!(
        cot_result.expression,
        expected_quotient(subtract(cos_square, sin_square), sin_double,)
            .with_domain_condition(DomainCondition::NonZero(function("sin", doubled.clone())))
    );

    let tanh_result = trig_identity(
        &function("tanh", doubled),
        TrigIdentityGoal::DoubleAngleExpansion,
    )
    .expect("hyperbolic tangent double-angle formula is in the table");
    let hyperbolic_numerator = Expr::mul([Expr::integer(2), sinh_x.clone(), cosh_x.clone()]);
    let hyperbolic_denominator = Expr::add([
        Expr::pow(cosh_x, BigInt::from(2)).expect("square is defined"),
        Expr::pow(sinh_x, BigInt::from(2)).expect("square is defined"),
    ]);
    assert_eq!(
        tanh_result.expression,
        expected_quotient(hyperbolic_numerator, hyperbolic_denominator.clone())
    );
    assert!(
        tanh_result
            .expression
            .domain_conditions()
            .contains(&DomainCondition::NonZero(hyperbolic_denominator))
    );
}

#[test]
fn power_reduction_and_tanh_pythagorean_forms_are_guarded() {
    let x = symbol("x");
    let sin_square = function_power("sin", x.clone());
    let reduced = trig_identity(&sin_square, TrigIdentityGoal::PowerReduction)
        .expect("sine power reduction is in the table");
    let expected = Expr::mul([
        Expr::rational(1, 2).expect("one half is exact"),
        Expr::add([
            Expr::integer(1),
            Expr::mul([
                Expr::integer(-1),
                function("cos", Expr::mul([Expr::integer(2), x.clone()])),
            ]),
        ]),
    ]);
    assert_eq!(reduced.expression, expected);

    let tanh_pyth = Expr::add([
        Expr::integer(1),
        Expr::mul([Expr::integer(-1), function_power("tanh", x.clone())]),
    ]);
    let tanh_result = trig_identity(&tanh_pyth, TrigIdentityGoal::PythagoreanReduction)
        .expect("tanh Pythagorean identity is in the table");
    let cosh = function("cosh", x);
    assert_eq!(
        tanh_result.expression,
        Expr::pow(cosh.clone(), BigInt::from(-2)).expect("cosh reciprocal square retains a guard")
    );
    assert!(
        tanh_result
            .expression
            .domain_conditions()
            .contains(&DomainCondition::NonZero(cosh))
    );
}

#[test]
fn limits_are_transactional_and_unknown_heads_remain_unchanged() {
    let x = symbol("x");
    let source = function("sin", Expr::add([x.clone(), symbol("y")]));
    let error = trig_identity_with_limits(
        &source,
        TrigIdentityGoal::AdditionExpansion,
        TrigIdentityLimits {
            max_expression_nodes: DEFAULT_TRIG_IDENTITY_EXPRESSION_NODE_LIMIT,
            max_rewrites: 0,
        },
    )
    .expect_err("the selected rewrite exceeds the zero rewrite budget");
    assert_eq!(
        error,
        TrigIdentityError::ResourceLimit {
            resource: TrigIdentityResource::Rewrites,
            limit: 0,
        }
    );

    let unknown = function("custom", Expr::add([x, symbol("y")]));
    let unchanged = trig_identity(&unknown, TrigIdentityGoal::AdditionExpansion)
        .expect("unknown function heads are left intact");
    assert_eq!(unchanged.expression, unknown);
    assert_eq!(unchanged.rewrites, 0);

    let oversized = trig_identity_with_limits(
        &source,
        TrigIdentityGoal::AdditionExpansion,
        TrigIdentityLimits {
            max_expression_nodes: 1,
            max_rewrites: DEFAULT_TRIG_IDENTITY_REWRITE_LIMIT,
        },
    )
    .expect_err("the input exceeds the node budget before rewriting");
    assert_eq!(
        oversized,
        TrigIdentityError::ResourceLimit {
            resource: TrigIdentityResource::ExpressionNodes,
            limit: 1,
        }
    );
}
