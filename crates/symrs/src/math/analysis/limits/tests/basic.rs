use super::*;

#[test]
fn elementary_removable_singularities_have_exact_values() {
    let (x, _) = variable();
    let exp = Expr::apply("exp", [x.clone()]);
    let log = Expr::apply("log", [Expr::add([Expr::integer(1), x.clone()])]);
    let sin = Expr::apply("sin", [x.clone()]);
    let cos = Expr::apply("cos", [x.clone()]);
    let cases = [
        (
            ratio(Expr::add([exp.clone(), Expr::integer(-1)]), x.clone()),
            1,
            1,
        ),
        (ratio(log, x.clone()), 1, 1),
        (ratio(sin, x.clone()), 1, 1),
        (
            ratio(
                Expr::add([Expr::integer(1), Expr::mul([Expr::integer(-1), cos])]),
                power(x.clone(), 2),
            ),
            1,
            2,
        ),
        (
            ratio(
                Expr::add([
                    exp,
                    Expr::integer(-1),
                    Expr::mul([Expr::integer(-1), x.clone()]),
                ]),
                power(x.clone(), 2),
            ),
            1,
            2,
        ),
    ];
    for (expression, numerator, denominator) in cases {
        assert_finite(
            eval(&expression, LimitDirection::Both),
            numerator,
            denominator,
        );
    }
}

#[test]
fn poles_use_exact_valuation_parity_and_coefficient_signs() {
    let (x, _) = variable();
    let reciprocal = power(x.clone(), -1);
    assert_eq!(
        eval(&reciprocal, LimitDirection::Right),
        LimitOutcome::PositiveInfinity
    );
    assert_eq!(
        eval(&reciprocal, LimitDirection::Left),
        LimitOutcome::NegativeInfinity
    );
    assert_eq!(
        eval(&reciprocal, LimitDirection::Both),
        LimitOutcome::NoTwoSidedLimit
    );
    assert_eq!(
        eval(&power(x.clone(), -2), LimitDirection::Both),
        LimitOutcome::PositiveInfinity
    );
    let negative_odd = Expr::mul([Expr::integer(-2), power(x.clone(), -3)]);
    assert_eq!(
        eval(&negative_odd, LimitDirection::Right),
        LimitOutcome::NegativeInfinity
    );
    assert_eq!(
        eval(&negative_odd, LimitDirection::Left),
        LimitOutcome::PositiveInfinity
    );
    let negative_even = Expr::mul([Expr::integer(-3), power(x, -2)]);
    assert_eq!(
        eval(&negative_even, LimitDirection::Both),
        LimitOutcome::NegativeInfinity
    );
}

#[test]
fn additive_rational_terms_are_combined_before_valuation() {
    let (x, _) = variable();
    let expression = Expr::add([
        power(x.clone(), -1),
        power(Expr::add([Expr::integer(1), x]), -1),
    ]);
    assert_eq!(
        eval(&expression, LimitDirection::Right),
        LimitOutcome::PositiveInfinity
    );
    assert_eq!(
        eval(&expression, LimitDirection::Left),
        LimitOutcome::NegativeInfinity
    );
    assert_eq!(
        eval(&expression, LimitDirection::Both),
        LimitOutcome::NoTwoSidedLimit
    );
}

#[test]
fn higher_order_zeros_nested_functions_and_constants_are_supported() {
    let (x, _) = variable();
    assert_finite(
        eval(
            &ratio(power(x.clone(), 5), power(x.clone(), 2)),
            LimitDirection::Both,
        ),
        0,
        1,
    );
    assert_finite(
        eval(
            &ratio(
                Expr::apply(
                    "log",
                    [Expr::add([
                        Expr::integer(1),
                        Expr::apply("sin", [x.clone()]),
                    ])],
                ),
                x.clone(),
            ),
            LimitDirection::Both,
        ),
        1,
        1,
    );
    assert_finite(eval(&Expr::integer(7), LimitDirection::Both), 7, 1);
    assert_finite(eval(&Expr::integer(0), LimitDirection::Both), 0, 1);
    let guarded_zero = Expr::mul([Expr::integer(0), power(x, -1)]);
    assert_finite(eval(&guarded_zero, LimitDirection::Both), 0, 1);
}

#[test]
fn finite_limit_does_not_erase_original_source_guards() {
    let (x, _) = variable();
    let expression = ratio(
        Expr::add([Expr::apply("exp", [x.clone()]), Expr::integer(-1)]),
        x.clone(),
    );
    let original_guards = expression.domain_conditions().to_vec();
    assert!(original_guards.contains(&DomainCondition::NonZero(x)));
    assert_finite(eval(&expression, LimitDirection::Both), 1, 1);
    assert_eq!(expression.domain_conditions(), original_guards);
}

#[test]
fn domain_conditions_are_checked_per_requested_side() {
    let (x, _) = variable();
    let positive_x =
        DomainCondition::predicate(crate::math::REAL_POSITIVE_DOMAIN_PREDICATE, [x.clone()]);
    let guarded = Expr::integer(2).with_domain_condition(positive_x);
    assert_finite(eval(&guarded, LimitDirection::Right), 2, 1);
    assert_eq!(
        eval(&guarded, LimitDirection::Left),
        LimitOutcome::NoApproach
    );
    assert_eq!(
        eval(&guarded, LimitDirection::Both),
        LimitOutcome::NoTwoSidedLimit
    );

    let opaque = Expr::integer(2)
        .with_domain_condition(DomainCondition::predicate("package.unknown_condition", [x]));
    assert_eq!(eval(&opaque, LimitDirection::Right), LimitOutcome::Unknown);
}

#[test]
fn finite_order_budget_is_unknown_and_oscillatory_grammar_is_unsupported() {
    let (x, variable) = variable();
    let cancelled = ratio(power(x.clone(), 5), power(x.clone(), 4));
    let high_order = ratio(
        power(Expr::apply("sin", [x.clone()]), 5),
        power(x.clone(), 4),
    );
    let constrained = LimitLimits {
        max_taylor_order: 3,
        ..LimitLimits::default()
    };
    assert_finite(
        limit(&cancelled, &variable, LimitDirection::Right, constrained).expect("limits are valid"),
        0,
        1,
    );
    assert_eq!(
        limit(&high_order, &variable, LimitDirection::Right, constrained)
            .expect("limits are valid"),
        LimitOutcome::Unknown
    );
    assert_finite(eval(&high_order, LimitDirection::Right), 0, 1);

    let oscillatory = Expr::apply("sin", [power(x, -1)]);
    assert_eq!(
        eval(&oscillatory, LimitDirection::Both),
        LimitOutcome::Unsupported
    );
}

#[test]
fn resource_and_configuration_limits_are_explicit() {
    let (x, variable) = variable();
    let expression = Expr::add([x, Expr::integer(1)]);
    let constrained = LimitLimits {
        max_taylor_order: 8,
        max_expression_nodes: 1,
    };
    assert_eq!(
        limit(&expression, &variable, LimitDirection::Both, constrained).expect("limits are valid"),
        LimitOutcome::ResourceLimit
    );
    let order = MAX_LIMIT_TAYLOR_ORDER + 1;
    let monomial = power(Expr::symbol("x"), order as i64);
    assert_eq!(
        limit(
            &monomial,
            &variable,
            LimitDirection::Both,
            LimitLimits::default().with_max_taylor_order(MAX_LIMIT_TAYLOR_ORDER)
        ),
        Ok(LimitOutcome::Unknown)
    );
    for limits in [
        LimitLimits::default().with_max_taylor_order(order),
        LimitLimits::unbounded(),
    ] {
        assert_eq!(
            limit(&monomial, &variable, LimitDirection::Both, limits),
            Ok(LimitOutcome::Finite(Expr::integer(0)))
        );
    }
    assert_eq!(
        limit(
            &expression,
            &variable,
            LimitDirection::Both,
            LimitLimits::unbounded().with_max_expression_nodes(0)
        ),
        Err(LimitError::EmptyExpressionNodeLimit)
    );
}
