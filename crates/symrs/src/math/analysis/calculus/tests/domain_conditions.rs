use super::*;

#[test]
fn guarded_zero_power_keeps_its_original_restriction() {
    let x = Expr::symbol("x");
    assert!(power(x.clone(), 0).domain_conditions().is_empty());
    let source = power(
        x.clone()
            .with_domain_condition(DomainCondition::NonZero(x.clone())),
        0,
    );

    let derivative =
        differentiate(&source, &Symbol::new("x")).expect("guarded zero-power derivative");

    assert_eq!(derivative.as_rational(), Some(&BigRational::zero()));
    assert_eq!(derivative.domain_conditions(), source.domain_conditions());
    assert_eq!(
        derivative.domain_conditions(),
        &[DomainCondition::NonZero(x)]
    );
}

#[test]
fn normalized_x_over_x_keeps_its_nonzero_guard_after_differentiation() {
    let symbol = Symbol::new("x");
    let x = Expr::symbol(symbol.name());
    let source = Expr::mul([x.clone(), power(x.clone(), -1)]);
    assert_eq!(source.as_rational(), Some(&BigRational::one()));
    assert_eq!(source.domain_conditions(), &[DomainCondition::NonZero(x)]);

    let derivative = differentiate(&source, &symbol).expect("derivative of x/x");
    let actual_value = RationalFunction::from_expr_algebraic(&derivative)
        .expect("derivative has a rational value");
    let expected_value = quotient_rule_oracle(&source, &symbol);

    assert_eq!(actual_value, expected_value);
    assert_eq!(derivative.as_rational(), Some(&BigRational::zero()));
    assert_eq!(derivative.domain_conditions(), source.domain_conditions());
}

#[test]
fn logarithm_domains_are_explicit_and_are_not_proved_or_discharged() {
    let x = Expr::symbol("x");
    let y = Symbol::new("y");

    // This argument is positive for every real x, but positivity remains
    // an explicit requirement rather than an attempted proof.
    let positive_quadratic = Expr::add([power(x.clone(), 2), Expr::integer(1)]);
    let valid_log = Expr::apply("log", [positive_quadratic.clone()]);
    let valid_derivative = differentiate(&valid_log, &y).expect("constant derivative");
    assert_eq!(
        valid_derivative,
        Expr::integer(0).with_domain_condition(positive(positive_quadratic))
    );

    // The API also represents empty-domain and undecided logarithms with
    // the same predicate; it does not evaluate or reject these inputs.
    for invalid_argument in [Expr::integer(0), Expr::integer(-1)] {
        let source = Expr::apply("log", [invalid_argument.clone()]);
        let derivative = differentiate(&source, &y).expect("formal derivative");
        assert_eq!(
            derivative,
            Expr::integer(0).with_domain_condition(positive(invalid_argument))
        );
    }

    let uncertain_log = Expr::apply("log", [x.clone()]);
    let uncertain_derivative =
        differentiate(&uncertain_log, &Symbol::new("x")).expect("formal logarithm derivative");
    assert_eq!(
        uncertain_derivative,
        power(x.clone(), -1).with_domain_condition(positive(x))
    );
}

#[test]
fn log_abs_is_distinct_and_differentiable_on_both_signs() {
    let variable = Symbol::new("x");
    let x = Expr::symbol("x");
    let source = Expr::log_abs(x.clone());
    assert!(matches!(
        source.view(),
        ExprView::Function { function, .. } if function.name() == "log_abs"
    ));
    assert_ne!(source, Expr::apply("log", [x.clone()]));
    assert_eq!(
        source.domain_conditions(),
        &[DomainCondition::NonZero(x.clone())]
    );

    let derivative = differentiate(&source, &variable).expect("log_abs derivative");
    assert_eq!(derivative, power(x.clone(), -1));
    assert_eq!(
        derivative.domain_conditions(),
        &[DomainCondition::NonZero(x.clone())]
    );
    assert_eq!(
        algebraic_value_at(&derivative, &variable, 1),
        BigRational::one()
    );
    assert_eq!(
        algebraic_value_at(&derivative, &variable, -1),
        BigRational::from_integer(BigInt::from(-1))
    );

    for nonzero_argument in [Expr::integer(1), Expr::integer(-1)] {
        assert!(
            Expr::log_abs(nonzero_argument)
                .domain_conditions()
                .is_empty()
        );
    }

    let zero_log_abs = Expr::log_abs(Expr::integer(0));
    assert_eq!(
        zero_log_abs.domain_conditions(),
        &[DomainCondition::NonZero(Expr::integer(0))]
    );
    assert_eq!(
        differentiate(&zero_log_abs, &variable).expect("formal derivative on empty domain"),
        Expr::integer(0).with_domain_condition(DomainCondition::NonZero(Expr::integer(0)))
    );
}

#[test]
fn ordinary_log_and_log_abs_keep_separate_domain_conditions() {
    let variable = Symbol::new("x");
    let x = Expr::symbol("x");
    let positive_argument = Expr::add([x.clone(), Expr::integer(2)]);
    let nonzero_argument = Expr::add([x.clone(), Expr::integer(-1)]);
    let expression = Expr::add([
        Expr::apply("log", [positive_argument.clone()]),
        Expr::log_abs(nonzero_argument.clone()),
    ]);

    let derivative = differentiate(&expression, &variable).expect("combined derivative");
    assert!(
        derivative
            .domain_conditions()
            .contains(&positive(positive_argument))
    );
    assert!(
        derivative
            .domain_conditions()
            .contains(&DomainCondition::NonZero(nonzero_argument))
    );
}

#[test]
fn opaque_domain_predicates_are_preserved_without_interpretation() {
    let x = Expr::symbol("x");
    let variable = Symbol::new("x");
    let source = x.with_domain_condition(DomainCondition::predicate(
        "test::opaque_domain",
        [Expr::symbol("x")],
    ));

    let derivative = differentiate(&source, &variable).expect("formal derivative");

    assert_eq!(derivative.as_rational(), Some(&BigRational::one()));
    assert_eq!(derivative.domain_conditions(), source.domain_conditions());
}
