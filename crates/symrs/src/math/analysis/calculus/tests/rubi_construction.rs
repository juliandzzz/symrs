use super::*;

#[test]
fn symbolic_derivative_family_applies_the_chain_rule_and_preserves_domains() {
    let x = Expr::symbol("x");
    let variable = Symbol::new("x");
    let order = Expr::symbol("n");
    let f = Expr::symbol("f");
    let u = Expr::add([Expr::integer(3), Expr::mul([Expr::integer(2), x.clone()])]);
    let derivative = rubi_function("Derivative", vec![order.clone(), f.clone(), u.clone()])
        .unwrap()
        .with_domain_condition(DomainCondition::NonZero(x));

    let expected = Expr::mul([
        Expr::integer(2),
        Expr::apply("Derivative", [Expr::add([order, Expr::integer(1)]), f, u]),
    ])
    .with_conditions(derivative.domain_conditions().iter().cloned());
    assert_eq!(differentiate(&derivative, &variable), Ok(expected));
}

#[test]
fn symbolic_derivative_order_zero_is_function_application() {
    let x = Expr::symbol("x");
    let condition = DomainCondition::NonZero(x.clone());
    let order = Expr::integer(0).with_domain_condition(condition.clone());
    let f = Expr::symbol("sin");
    let expected = Expr::apply("sin", [x.clone()]).with_domain_condition(condition);
    assert_eq!(
        rubi_function("Derivative", vec![order, f.clone(), x.clone()]),
        Ok(expected)
    );

    let antiderivative = rubi_function("Derivative", vec![Expr::integer(-1), f, x.clone()])
        .expect("Rubi permits negative orders");
    assert_eq!(
        differentiate(&antiderivative, &Symbol::new("x")),
        Ok(Expr::apply("sin", [x]))
    );
}

#[test]
fn symbolic_derivative_requires_independent_order_and_function_name() {
    let x = Expr::symbol("x");
    let variable = Symbol::new("x");
    for (order, function) in [
        (x.clone(), Expr::symbol("f")),
        (Expr::integer(1), x.clone()),
        (Expr::integer(1), Expr::apply("f", [Expr::symbol("y")])),
    ] {
        let derivative = Expr::apply("Derivative", [order, function, x.clone()]);
        assert_eq!(
            differentiate(&derivative, &variable),
            Err(DifferentiationError::UnsupportedFunction {
                function: "Derivative".to_owned(),
            })
        );
    }
    assert!(rubi_function("Derivative", vec![x]).is_err());
}

#[test]
fn rubi_function_families_construct_and_differentiate_with_real_domains() {
    let x = Expr::symbol("x");
    let variable = Symbol::new("x");
    let functions = [
        "Exp", "Log", "Sin", "Cos", "Tan", "Cot", "Sec", "Csc", "Sinh", "Cosh", "Tanh", "Coth",
        "Sech", "Csch", "ArcSin", "ArcCos", "ArcTan", "ArcCot", "ArcSec", "ArcCsc", "ArcSinh",
        "ArcCosh", "ArcTanh", "ArcCoth", "ArcSech", "ArcCsch",
    ];
    for name in functions {
        let expression = rubi_function(name, vec![x.clone()]).expect("supported Rubi function");
        differentiate(&expression, &variable).expect("exact chain derivative");
    }

    let sine = rubi_function("Sin", vec![x.clone()]).expect("active sine");
    assert_eq!(
        differentiate(&sine, &variable).expect("sine derivative"),
        Expr::apply("cos", [x.clone()])
    );
    for constant in [
        ExactConstant::EulerNumber,
        ExactConstant::Pi,
        ExactConstant::ImaginaryUnit,
    ] {
        let expression = Expr::exact_constant(constant);
        assert_eq!(
            differentiate(&expression, &variable).expect("constant derivative"),
            Expr::integer(0)
        );
    }

    let composed = rubi_function(
        "Sin",
        vec![rubi_function("ArcTanh", vec![x.clone()]).expect("ArcTanh")],
    )
    .expect("composed function");
    let derivative = differentiate(&composed, &variable).expect("composed chain derivative");
    assert!(
        derivative
            .domain_conditions()
            .contains(&open_unit_interval(x.clone()))
    );

    let arcsech = rubi_function("ArcSech", vec![x.clone()]).expect("ArcSech");
    let arcsech_derivative = differentiate(&arcsech, &variable).expect("ArcSech derivative");
    assert!(
        arcsech
            .domain_conditions()
            .contains(&DomainCondition::predicate(
                REAL_ARCSECH_DOMAIN_PREDICATE,
                [x.clone()]
            ))
    );
    assert!(
        arcsech_derivative
            .domain_conditions()
            .contains(&positive(x.clone()))
    );
    assert!(
        arcsech_derivative
            .domain_conditions()
            .iter()
            .any(|condition| {
                matches!(condition, DomainCondition::Predicate { name, .. }
                if name.as_ref() == REAL_POSITIVE_DOMAIN_PREDICATE)
            })
    );

    for name in ["ArcSec", "ArcCsc"] {
        let expression = rubi_function(name, vec![x.clone()]).expect("inverse secant family");
        assert!(
            expression
                .domain_conditions()
                .contains(&DomainCondition::predicate(
                    REAL_ARCSEC_DOMAIN_PREDICATE,
                    [x.clone()],
                ))
        );
        differentiate(&expression, &variable).expect("inverse secant derivative");
    }
}

#[test]
fn two_argument_arctan_uses_principal_axes_and_branch_aware_derivative() {
    let x = Expr::symbol("x");
    let y = Expr::symbol("y");
    let pi = Expr::exact_constant(ExactConstant::Pi);
    let half =
        Expr::from_rational(BigRational::new(BigInt::one(), BigInt::from(2))).expect("exact half");
    let pi_over_two = Expr::mul([pi.clone(), half]);

    assert_eq!(
        rubi_function("ArcTan", vec![Expr::integer(1), Expr::integer(0)])
            .expect("positive real axis"),
        Expr::integer(0)
    );
    assert_eq!(
        rubi_function("ArcTan", vec![Expr::integer(-1), Expr::integer(0)])
            .expect("negative real axis"),
        pi
    );
    let inherited = DomainCondition::predicate("test::arctan_source", [x.clone()]);
    let guarded_axis = Expr::integer(1).with_domain_condition(inherited.clone());
    let axis_value = rubi_function("ArcTan", vec![guarded_axis, Expr::integer(0)])
        .expect("guarded positive real axis");
    assert!(axis_value.domain_conditions().contains(&inherited));
    assert_eq!(
        rubi_function("ArcTan", vec![Expr::integer(0), Expr::integer(1)])
            .expect("positive imaginary axis"),
        pi_over_two
    );
    assert!(
        rubi_function("ArcTan", vec![Expr::integer(0), Expr::integer(0)])
            .expect("undefined origin remains represented")
            .domain_conditions()
            .iter()
            .any(|condition| matches!(condition, DomainCondition::NonZero(_)))
    );

    let phase =
        rubi_function("ArcTan", vec![x.clone(), y.clone()]).expect("general principal phase");
    let derivative =
        differentiate(&phase, &Symbol::new("x")).expect("two-argument chain derivative");
    let radius_squared = Expr::add([power(x.clone(), 2), power(y.clone(), 2)]);
    let numerator = Expr::add([
        Expr::mul([x.clone(), Expr::integer(0)]),
        Expr::mul([Expr::integer(-1), y.clone(), Expr::integer(1)]),
    ]);
    let expected = Expr::mul([numerator, power(radius_squared.clone(), -1)])
        .with_domain_condition(DomainCondition::predicate(
            REAL_ARCTAN2_DERIVATIVE_DOMAIN_PREDICATE,
            [x.clone(), y.clone()],
        ))
        .with_domain_condition(DomainCondition::NonZero(radius_squared));
    assert_eq!(derivative, expected);

    let constant_phase = rubi_function("ArcTan", vec![Expr::symbol("a"), Expr::symbol("b")])
        .expect("parameter phase");
    let constant_derivative = differentiate(&constant_phase, &Symbol::new("x"))
        .expect("parameter phase is constant in x");
    assert_eq!(
        constant_derivative,
        Expr::integer(0).with_conditions(constant_phase.domain_conditions().iter().cloned())
    );
    assert!(
        !constant_derivative
            .domain_conditions()
            .iter()
            .any(|condition| matches!(
                condition,
                DomainCondition::Predicate { name, .. }
                    if name.as_ref() == REAL_ARCTAN2_DERIVATIVE_DOMAIN_PREDICATE
            ))
    );
    assert!(matches!(
        differentiate(
            &Expr::apply("ArcTan", [x.clone(), y.clone(), Expr::integer(1)]),
            &Symbol::new("x")
        ),
        Err(DifferentiationError::UnsupportedFunctionArity {
            expected: 2,
            actual: 3,
            ..
        })
    ));
}

#[test]
fn rubi_inverse_heads_are_constructible_and_differentiable_without_dispatch() {
    let a = Expr::symbol("a");
    let b = Expr::symbol("b");
    let c = Expr::symbol("c");
    let x = Expr::symbol("x");
    let variable = Symbol::new("x");

    // Representative Rubi shape: (a + b ArcTan(c*x))^2, using only an
    // integer outer power supported by the expression grammar.
    let tangent_argument = Expr::mul([c, x.clone()]);
    let tangent_expression = Expr::add([
        a.clone(),
        Expr::mul([b.clone(), Expr::arctan(tangent_argument)]),
    ]);
    let tangent_integrand = power(tangent_expression, 2);
    let tangent_derivative = differentiate(&tangent_integrand, &variable)
        .expect("Rubi ArcTan expression differentiates");
    assert!(
        tangent_derivative
            .domain_conditions()
            .iter()
            .all(|condition| {
                !matches!(condition, DomainCondition::Predicate { name, .. }
            if name.as_ref() == REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE
                || name.as_ref() == REAL_OUTSIDE_CLOSED_UNIT_INTERVAL_DOMAIN_PREDICATE)
            })
    );

    let hyperbolic_argument = Expr::add([a, Expr::mul([b, x.clone()])]);
    let atanh_expression = Expr::arctanh(hyperbolic_argument.clone());
    let atanh_derivative = differentiate(&atanh_expression, &variable)
        .expect("Rubi ArcTanh expression differentiates");
    assert!(
        atanh_derivative
            .domain_conditions()
            .contains(&open_unit_interval(hyperbolic_argument.clone()))
    );

    let acoth_expression = Expr::arccoth(hyperbolic_argument.clone());
    let acoth_derivative = differentiate(&acoth_expression, &variable)
        .expect("Rubi ArcCoth expression differentiates");
    assert!(
        acoth_derivative
            .domain_conditions()
            .contains(&outside_closed_unit_interval(hyperbolic_argument))
    );
}

#[test]
fn real_inverse_constructors_carry_their_exact_domain_predicates() {
    let x = Expr::symbol("x");

    let asin = super::real_arcsin(x.clone());
    assert!(
        asin.domain_conditions()
            .contains(&DomainCondition::predicate(
                super::REAL_CLOSED_UNIT_INTERVAL_DOMAIN_PREDICATE,
                [x.clone()]
            ))
    );

    let acos = super::real_arccos(x.clone());
    assert!(
        acos.domain_conditions()
            .contains(&DomainCondition::predicate(
                super::REAL_CLOSED_UNIT_INTERVAL_DOMAIN_PREDICATE,
                [x.clone()]
            ))
    );

    let asinh = super::real_arcsinh(x.clone());
    assert!(
        asinh
            .domain_conditions()
            .contains(&DomainCondition::predicate(
                super::REAL_ARCSINH_DOMAIN_PREDICATE,
                [x.clone()]
            ))
    );

    let acosh = super::real_arccosh(x.clone());
    assert!(
        acosh
            .domain_conditions()
            .contains(&DomainCondition::predicate(
                super::REAL_ARCCOSH_DOMAIN_PREDICATE,
                [x.clone()]
            ))
    );
}
