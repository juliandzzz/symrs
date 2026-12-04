use super::*;

fn ode(derivative_coefficient: Expr, remainder: Expr) -> (FirstOrderOde, Symbol, Symbol, Symbol) {
    let independent = Symbol::new("x");
    let dependent = Symbol::new("y");
    let integration_constant = Symbol::new("C");
    (
        FirstOrderOde::new(
            independent.clone(),
            dependent.clone(),
            derivative_coefficient,
            remainder,
        ),
        independent,
        dependent,
        integration_constant,
    )
}

#[test]
fn solves_constant_coefficient_linear_ode_and_verifies_residual() {
    let y = Expr::symbol("y");
    let remainder = Expr::add([Expr::mul([Expr::integer(2), y.clone()]), Expr::integer(-6)]);
    let (ode, _, _, constant) = ode(Expr::integer(1), remainder);
    let OdeSolveOutcome::Solved(solution) =
        solve_first_order_ode(&ode, &constant).expect("solve constant-coefficient ODE")
    else {
        panic!("constant-coefficient equation is supported");
    };

    let x = Expr::symbol("x");
    let expected = Expr::add([
        Expr::integer(3),
        Expr::mul([
            Expr::symbol("C"),
            Expr::apply("exp", [Expr::mul([Expr::integer(-2), x])]),
        ]),
    ]);
    assert_eq!(solution.expression(), &expected);
    assert!(is_zero(solution.verification_residual()));
    assert!(solution.singular_points().is_empty());
}

#[test]
fn solves_zero_linear_coefficient_with_exact_rational_initial_data() {
    let (ode, _, _, constant) = ode(Expr::integer(1), Expr::integer(-3));
    let OdeSolveOutcome::Solved(solution) = solve_first_order_ode_with_initial_condition(
        &ode,
        &constant,
        &Expr::integer(2),
        &Expr::integer(7),
    )
    .expect("solve and apply initial condition") else {
        panic!("constant-coefficient equation is supported");
    };

    let x = Expr::symbol("x");
    assert_eq!(
        solution.expression(),
        &Expr::add([Expr::integer(1), Expr::mul([Expr::integer(3), x])])
    );
    assert!(is_zero(solution.verification_residual()));
    let condition = solution
        .initial_condition()
        .expect("initial condition recorded");
    assert_eq!(condition.point(), &Expr::integer(2));
    assert_eq!(condition.value(), &Expr::integer(7));
}

#[test]
fn applies_initial_data_to_nonzero_constant_coefficient_family() {
    let y = Expr::symbol("y");
    let (ode, _, _, constant) = ode(
        Expr::integer(1),
        Expr::add([Expr::mul([Expr::integer(2), y]), Expr::integer(-6)]),
    );
    let OdeSolveOutcome::Solved(solution) = solve_first_order_ode_with_initial_condition(
        &ode,
        &constant,
        &Expr::integer(1),
        &Expr::integer(4),
    )
    .expect("solve with exponential initial value") else {
        panic!("constant-coefficient equation is supported");
    };
    let x = Expr::symbol("x");
    assert_eq!(
        solution.expression(),
        &Expr::add([
            Expr::integer(3),
            Expr::mul([
                Expr::apply("exp", [Expr::integer(2)]),
                Expr::apply("exp", [Expr::mul([Expr::integer(-2), x])]),
            ]),
        ])
    );
    assert!(is_zero(solution.verification_residual()));
}

#[test]
fn solves_euler_equation_with_singularity_and_initial_condition() {
    let x = Expr::symbol("x");
    let y = Expr::symbol("y");
    let remainder = Expr::mul([Expr::integer(-2), y]);
    let (ode, _, _, constant) = ode(x, remainder);
    let OdeSolveOutcome::Solved(solution) = solve_first_order_ode_with_initial_condition(
        &ode,
        &constant,
        &Expr::integer(2),
        &Expr::integer(12),
    )
    .expect("solve Euler equation away from singular point") else {
        panic!("Euler equation is supported");
    };

    let x = Expr::symbol("x");
    assert_eq!(
        solution.expression(),
        &Expr::mul([Expr::integer(3), Expr::pow(x.clone(), 2).expect("square"),])
            .with_domain_condition(DomainCondition::NonZero(x.clone()))
    );
    assert_eq!(solution.singular_points(), &[Expr::integer(0)]);
    assert!(
        solution
            .domain_conditions()
            .contains(&DomainCondition::NonZero(x))
    );
    assert!(is_zero(solution.verification_residual()));
}

#[test]
fn solves_negative_integer_euler_power_on_negative_interval() {
    let y = Expr::symbol("y");
    let (ode, _, _, constant) = ode(Expr::symbol("x"), Expr::mul([Expr::integer(2), y]));
    let OdeSolveOutcome::Solved(solution) = solve_first_order_ode_with_initial_condition(
        &ode,
        &constant,
        &Expr::integer(-2),
        &Expr::integer(3),
    )
    .expect("solve negative-power Euler equation on x < 0") else {
        panic!("integer Euler equation is supported");
    };
    let x = Expr::symbol("x");
    assert_eq!(
        solution.expression(),
        &Expr::mul([
            Expr::integer(12),
            Expr::pow(x.clone(), -2).expect("inverse square"),
        ])
    );
    assert!(
        solution
            .domain_conditions()
            .contains(&DomainCondition::NonZero(x))
    );
    assert!(is_zero(solution.verification_residual()));
}

#[test]
fn rejects_initial_data_at_euler_singularity() {
    let (ode, _, _, constant) = ode(
        Expr::symbol("x"),
        Expr::mul([Expr::integer(-1), Expr::symbol("y")]),
    );
    assert_eq!(
        solve_first_order_ode_with_initial_condition(
            &ode,
            &constant,
            &Expr::integer(0),
            &Expr::integer(2),
        ),
        Err(OdeError::SingularInitialPoint)
    );
}

#[test]
fn nonlinear_equations_return_typed_unsupported() {
    let y = Expr::symbol("y");
    let nonlinear = Expr::pow(y, 2).expect("square");
    let (ode, _, _, constant) = ode(Expr::integer(1), nonlinear);
    assert_eq!(
        solve_first_order_ode(&ode, &constant).expect("classify nonlinear ODE"),
        OdeSolveOutcome::Unsupported(OdeUnsupported::NonlinearEquation)
    );
}

#[test]
fn fractional_euler_power_is_typed_unsupported() {
    let y = Expr::symbol("y");
    let half = Expr::rational(1, 2).expect("rational coefficient");
    let (ode, _, _, constant) = ode(Expr::symbol("x"), Expr::mul([half, y]));
    assert_eq!(
        solve_first_order_ode(&ode, &constant).expect("classify fractional Euler ODE"),
        OdeSolveOutcome::Unsupported(OdeUnsupported::NonIntegerEulerExponent)
    );
}

#[test]
fn euler_exponent_limit_is_reported_without_partial_solution() {
    let y = Expr::symbol("y");
    let (ode, _, _, constant) = ode(
        Expr::symbol("x"),
        Expr::mul([Expr::integer(-(MAX_ODE_POWER_MAGNITUDE + 1)), y]),
    );
    assert_eq!(
        solve_first_order_ode(&ode, &constant).expect("check Euler power limit"),
        OdeSolveOutcome::ResourceLimit(OdeResourceLimit::PowerMagnitude {
            maximum: MAX_ODE_POWER_MAGNITUDE,
        })
    );
}

#[test]
fn input_expression_node_limit_is_reported() {
    let large_remainder =
        Expr::add((0..=MAX_ODE_EXPRESSION_NODES).map(|index| Expr::symbol(format!("p{index}"))));
    let (ode, _, _, constant) = ode(Expr::integer(1), large_remainder);
    assert!(matches!(
        solve_first_order_ode(&ode, &constant),
        Ok(OdeSolveOutcome::ResourceLimit(
            OdeResourceLimit::ExpressionNodes { maximum, .. }
        )) if maximum == MAX_ODE_EXPRESSION_NODES
    ));
}

#[test]
fn arbitrary_candidate_is_plugged_into_original_equation() {
    let y = Expr::symbol("y");
    let (ode, _, _, _) = ode(
        Expr::integer(1),
        Expr::add([Expr::mul([Expr::integer(2), y]), Expr::integer(-6)]),
    );
    let x = Expr::symbol("x");
    let candidate = Expr::add([
        Expr::integer(3),
        Expr::mul([
            Expr::symbol("K"),
            Expr::apply("exp", [Expr::mul([Expr::integer(-2), x])]),
        ]),
    ]);
    let residual = verify_first_order_ode_solution(&ode, &candidate)
        .expect("differentiate and substitute candidate");
    assert!(is_zero(&residual));
}

#[test]
fn verifier_rejects_dependent_symbol_as_free_candidate() {
    let (equation, _, dependent, _) = ode(Expr::integer(1), Expr::integer(0));
    assert_eq!(
        verify_first_order_ode_solution(&equation, &Expr::symbol(dependent.name())),
        Err(OdeError::DependentVariableInCandidate("y".to_owned()))
    );
}

#[test]
fn verifier_accepts_constant_candidate_for_zero_derivative() {
    let (equation, _, _, _) = ode(Expr::integer(1), Expr::integer(0));
    let residual = verify_first_order_ode_solution(&equation, &Expr::integer(3))
        .expect("verify constant solution of y'=0");
    assert!(is_zero(&residual));
}

#[test]
fn verifier_accepts_exponential_candidate_for_y_prime_equals_y() {
    let y = Expr::symbol("y");
    let remainder = Expr::mul([Expr::integer(-1), y]);
    let (equation, independent, _, _) = ode(Expr::integer(1), remainder);
    let candidate = Expr::apply("exp", [Expr::symbol(independent.name())]);
    let residual =
        verify_first_order_ode_solution(&equation, &candidate).expect("verify exp(x) solves y'=y");
    assert!(is_zero(&residual));
}

#[test]
fn verifier_rejects_dependent_symbol_nested_in_function_and_power() {
    let (equation, _, dependent, _) = ode(Expr::integer(1), Expr::integer(0));
    let square = Expr::pow(Expr::symbol(dependent.name()), 2).expect("square");
    let candidate = Expr::apply("sin", [square]);
    assert_eq!(
        verify_first_order_ode_solution(&equation, &candidate),
        Err(OdeError::DependentVariableInCandidate("y".to_owned()))
    );
}

#[test]
fn rejects_nonrational_and_colliding_initial_data_symbols() {
    let y = Expr::symbol("y");
    let (ode, _, _, constant) = ode(Expr::integer(1), y);
    assert_eq!(
        solve_first_order_ode_with_initial_condition(
            &ode,
            &constant,
            &Expr::apply("exp", [Expr::integer(1)]),
            &Expr::integer(1),
        ),
        Err(OdeError::InvalidInitialCondition)
    );
    assert_eq!(
        solve_first_order_ode(&ode, &Symbol::new("x")),
        Err(OdeError::InvalidSymbols)
    );
}
