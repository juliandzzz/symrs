use super::*;

#[test]
fn square_root_derivative_reuses_the_exact_real_rational_power_path() {
    let x = Expr::symbol("x");
    let variable = Symbol::new("x");
    let radicand = Expr::add([
        Expr::integer(1),
        Expr::pow(x.clone(), BigInt::from(2)).expect("x square"),
    ]);
    let source = Expr::apply("sqrt", [radicand.clone()]);
    let derivative = differentiate(&source, &variable).expect("exact square-root chain rule");
    let expected_reduced_power = real_rational_power(
        radicand.clone(),
        BigRational::new(BigInt::from(-1), BigInt::from(2)),
    )
    .expect("exact inverse square-root power");
    let source_power =
        Expr::pow_rational(radicand, BigRational::new(BigInt::one(), BigInt::from(2)))
            .expect("real square-root branch");
    let expected = Expr::mul([x, expected_reduced_power])
        .with_conditions(source_power.domain_conditions().iter().cloned());

    assert_eq!(derivative, expected);
}

#[test]
fn real_rational_power_derivatives_reuse_exact_branch_domains() {
    let x = Expr::symbol("x");
    let variable = Symbol::new("x");
    let half = BigRational::new(BigInt::one(), BigInt::from(2));
    let three_halves = BigRational::new(BigInt::from(3), BigInt::from(2));

    let square_root = real_rational_power(x.clone(), half.clone()).expect("real square root");
    let derivative = differentiate(&square_root, &variable).expect("square-root derivative");
    assert!(
        derivative
            .domain_conditions()
            .contains(&DomainCondition::predicate(
                REAL_RATIONAL_POWER_DOMAIN_PREDICATE,
                [
                    x.clone(),
                    Expr::from_rational(half.clone()).expect("exact exponent")
                ],
            ))
    );
    assert!(
        derivative
            .domain_conditions()
            .contains(&DomainCondition::predicate(
                RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE,
                [x.clone()],
            ))
    );
    assert!(
        derivative
            .domain_conditions()
            .contains(&DomainCondition::NonZero(x.clone()))
    );
    let has_negative_half = {
        let mut found = false;
        derivative.visit_unique(|node| {
            if let ExprView::RationalPow { exponent, .. } = node.view()
                && *exponent == BigRational::new(-BigInt::one(), BigInt::from(2))
            {
                found = true;
            }
        });
        found
    };
    assert!(has_negative_half);

    let power_three_halves =
        real_rational_power(x.clone(), three_halves.clone()).expect("real three-halves power");
    let expected = Expr::mul([
        Expr::from_rational(three_halves).expect("exact coefficient"),
        real_rational_power(x.clone(), half).expect("reduced square-root power"),
    ])
    .with_conditions(power_three_halves.domain_conditions().iter().cloned())
    // Even-denominator powers are restricted to the open interior of their
    // half-line domain, so the derivative carries an explicit nonzero guard.
    .with_domain_condition(DomainCondition::NonZero(x.clone()));
    assert_eq!(
        differentiate(&power_three_halves, &variable).expect("three-halves derivative"),
        expected
    );

    let odd_root = real_rational_power(x.clone(), BigRational::new(BigInt::one(), BigInt::from(3)))
        .expect("odd-denominator real root");
    let odd_derivative = differentiate(&odd_root, &variable).expect("odd-root derivative");
    assert!(!odd_derivative.domain_conditions().iter().any(|condition| {
        matches!(condition, DomainCondition::Predicate { name, .. }
            if name.as_ref() == RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE)
    }));
    assert!(
        odd_derivative
            .domain_conditions()
            .contains(&DomainCondition::NonZero(x))
    );
}

#[test]
fn noninteger_rational_power_derivative_preserves_source_and_open_domain() {
    let x = Expr::symbol("x");
    let variable = Symbol::new("x");
    let exponent = BigRational::new(BigInt::from(2), BigInt::from(3));
    let source = crate::math::rational_power::real_rational_power(x.clone(), exponent.clone())
        .expect("real rational power");

    let derivative = differentiate(&source, &variable).expect("rational-power derivative");
    let reduced = crate::math::rational_power::real_rational_power(
        x.clone(),
        exponent.clone() - BigRational::one(),
    )
    .expect("reduced real rational power");
    let expected = Expr::mul([
        Expr::from_rational(exponent).expect("rational coefficient"),
        reduced,
    ])
    .with_domain_condition(DomainCondition::NonZero(x));
    let expected = source
        .domain_conditions()
        .iter()
        .cloned()
        .fold(expected, |expression, condition| {
            expression.with_domain_condition(condition)
        });

    assert_eq!(derivative, expected);
    for condition in source.domain_conditions() {
        assert!(derivative.domain_conditions().contains(condition));
    }
}

#[test]
fn rational_power_derivative_uses_open_domain_without_blanket_zero_guard() {
    let x = Expr::symbol("x");
    let variable = Symbol::new("x");
    let exponent = BigRational::new(BigInt::from(4), BigInt::from(3));
    let source = crate::math::rational_power::real_rational_power(x.clone(), exponent)
        .expect("real 4/3 power");
    let derivative = differentiate(&source, &variable).expect("derivative exists at zero");
    assert!(
        !derivative
            .domain_conditions()
            .contains(&DomainCondition::NonZero(x))
    );

    let x = Expr::symbol("x");
    let half_line_power = crate::math::rational_power::real_rational_power(
        x.clone(),
        BigRational::new(BigInt::from(3), BigInt::from(2)),
    )
    .expect("real 3/2 power");
    let half_line_derivative =
        differentiate(&half_line_power, &variable).expect("interior derivative");
    assert!(
        half_line_derivative
            .domain_conditions()
            .contains(&DomainCondition::NonZero(x))
    );
}

#[test]
fn real_power_requires_defined_positive_base_and_states_that_it_does_not_discharge_it() {
    let x = Expr::symbol("x");
    let y = Expr::symbol("y");
    let powered = super::real_power(x.clone(), y.clone());

    assert!(
        powered
            .domain_conditions()
            .contains(&DomainCondition::predicate(
                super::REAL_POWER_DOMAIN_PREDICATE,
                [x.clone(), y.clone()]
            ))
    );
    // The predicate is a requirement, not a proof: constructing it must not
    // add a discharged NonZero/positive fact about the base.
    assert!(
        !powered
            .domain_conditions()
            .iter()
            .any(|c| matches!(c, DomainCondition::NonZero(_)))
    );
}

#[test]
fn real_power_derivative_is_exact_and_keeps_the_source_domain_condition() {
    let variable = Symbol::new("x");
    let x = Expr::symbol("x");
    let y = Expr::symbol("y");

    // d/dx x^y = y * x^-1 * x^y for an x-independent exponent, with the
    // exact nonzero(x) requirement introduced by the x^-1 factor and the
    // source real_power_domain(x, y) requirement retained.
    let derivative = differentiate(&super::real_power(x.clone(), y.clone()), &variable)
        .expect("real_power is differentiable in its base");

    let expected = Expr::mul([
        y.clone(),
        power(x.clone(), -1),
        super::real_power(x.clone(), y.clone()),
    ]);
    assert_eq!(derivative, expected);

    let conditions = derivative.domain_conditions().to_vec();
    assert!(conditions.contains(&DomainCondition::NonZero(x.clone())));
    assert!(conditions.contains(&DomainCondition::predicate(
        super::REAL_POWER_DOMAIN_PREDICATE,
        [x.clone(), y.clone()]
    )));
}

#[test]
fn real_power_rejects_wrong_arity_instead_of_guessing() {
    let variable = Symbol::new("x");
    let x = Expr::symbol("x");
    let malformed = Expr::apply(super::REAL_POWER_FUNCTION_NAME, [x]);

    assert!(matches!(
        differentiate(&malformed, &variable),
        Err(DifferentiationError::UnsupportedFunctionArity {
            expected: 2,
            actual: 1,
            ..
        })
    ));
}
