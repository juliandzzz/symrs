use symrs::{ExprExt, exp, parse_expr, simplify_elementary};

use super::*;

#[test]
fn implicit_regularizer_and_modified_flow_match_euler_through_quadratic_order() {
    let states = [Symbol::new("x"), Symbol::new("y")];
    let objective = expr("x^2*y + 1/3*y^3");
    let h = expr("h");
    let regularizer = implicit_regularizer(&objective, &states).unwrap();
    assert_identity(&regularizer, &expr("x^2*y^2 + 1/4*(x^2+y^2)^2"));

    let corrected = modified_objective(&objective, &states, &h).unwrap();
    assert_identity(
        &corrected,
        &expr("x^2*y + 1/3*y^3 + h*(x^2*y^2+1/4*(x^2+y^2)^2)"),
    );
    assert!(
        corrected
            .domain_conditions()
            .contains(&positive_condition(&h))
    );

    let drift = modified_gradient_flow(&objective, &states, &h).unwrap();
    // Add h Db b / 2, the contribution of the leading drift to the flow expansion.
    assert_identity(
        &Expr::add([drift[0].clone(), expr("h*(x^3 + 3*x*y^2)")]),
        &expr("-2*x*y"),
    );
    assert_identity(
        &Expr::add([drift[1].clone(), expr("h*(3*x^2*y + y^3)")]),
        &expr("-(x^2+y^2)"),
    );
}

#[test]
fn a_state_independent_step_is_not_differentiated() {
    let h = Expr::apply("fixed_step", [expr("p")]);
    let drift = modified_gradient_flow(&expr("x^2"), &[Symbol::new("x")], &h).unwrap();
    assert_identity(
        &drift[0],
        &Expr::add([expr("-2*x"), Expr::mul([expr("-2*x"), h.clone()])]),
    );
    assert!(
        drift[0]
            .domain_conditions()
            .contains(&positive_condition(&h))
    );
}

#[test]
fn sgd_matches_the_weak_second_coefficient_with_correlated_noise() {
    let states = [Symbol::new("x"), Symbol::new("y")];
    let time = Symbol::new("t");
    let h = expr("h");
    let factor =
        SymbolicExprMatrix::from_rows(vec![vec![expr("p")], vec![Expr::integer(-2)]]).unwrap();
    let modified =
        modified_sgd(&expr("x^2*y + 1/3*y^3"), &states, &h, time.clone(), &factor).unwrap();
    let covariance = modified.covariance().unwrap();
    assert_eq!(covariance.shape(), (2, 2));
    assert!(
        covariance
            .domain_conditions()
            .contains(&positive_condition(&h))
    );
    for (row, entries) in [["h*p^2", "-2*h*p"], ["-2*h*p", "4*h"]].iter().enumerate() {
        for (column, entry) in entries.iter().enumerate() {
            assert_identity(&covariance.entry(row, column).unwrap(), &expr(entry));
        }
    }

    let leading = SdeSystem::new(
        states.to_vec(),
        time,
        SdeConvention::Ito,
        vec![expr("-2*x*y"), expr("-(x^2+y^2)")],
        SymbolicExprMatrix::zeros(2, 0).unwrap(),
    )
    .unwrap();
    let observable = expr("x^2*y + x*y^2");
    let l0 = leading.infinitesimal_generator(&observable).unwrap();
    let lh = modified.infinitesimal_generator(&observable).unwrap();
    let l0_squared = leading.infinitesimal_generator(&l0).unwrap();
    let sde_increment_over_h = Expr::add([lh, Expr::mul([expr("1/2*h"), l0_squared])]);
    let sgd_increment_over_h = Expr::add([
        l0,
        expr("h*(((2*x*y)^2+p^2)*y + (2*x*y*(x^2+y^2)-2*p)*(2*x+2*y) + ((x^2+y^2)^2+4)*x)"),
    ]);
    assert_identity(&sde_increment_over_h, &sgd_increment_over_h);
}

#[test]
fn sgd_retains_noise_domain_even_for_omitted_zeros() {
    let condition = DomainCondition::NonZero(expr("p"));
    let zero = Expr::integer(0).with_domain_condition(condition.clone());
    let factor = SymbolicExprMatrix::from_rows(vec![vec![zero]]).unwrap();
    let modified = modified_sgd(
        &expr("x^2"),
        &[Symbol::new("x")],
        &expr("h"),
        Symbol::new("t"),
        &factor,
    )
    .unwrap();
    let covariance = modified.covariance().unwrap();
    assert_eq!(covariance.stored_entries(), 0);
    assert!(covariance.domain_conditions().contains(&condition));
}

#[test]
fn quadratic_mode_exponentiates_to_the_exact_euler_multiplier() {
    let h = expr("h");
    let lambda = expr("lambda");
    let rate = quadratic_flow_rate(&lambda, &h).unwrap();
    let multiplier = expr("1-h*lambda");
    assert!(rate.domain_conditions().contains(&positive_condition(&h)));
    assert!(
        rate.domain_conditions()
            .contains(&positive_condition(&multiplier))
    );
    let flow = simplify_elementary(&exp(Expr::mul([h.clone(), rate]))).unwrap();
    assert_identity(&flow, &multiplier);

    let zero_rate = quadratic_flow_rate(&Expr::integer(0), &h).unwrap();
    let unchanged = simplify_elementary(&exp(Expr::mul([h, zero_rate]))).unwrap();
    assert_identity(&unchanged, &Expr::integer(1));
}

#[test]
fn deterministic_construction_rejects_invalid_coordinates_steps_and_functions() {
    let x = Symbol::new("x");
    let states = [x.clone()];
    let f = expr("x^2");
    assert_eq!(
        implicit_regularizer(&f, &[]),
        Err(BackwardError::InvalidStates)
    );
    assert_eq!(
        implicit_regularizer(&f, &[x.clone(), x]),
        Err(BackwardError::InvalidStates)
    );
    let state_dependent_step =
        Expr::integer(1).with_domain_condition(DomainCondition::NonZero(expr("x")));
    for step in [expr("x^2"), state_dependent_step] {
        assert_eq!(
            modified_objective(&f, &states, &step),
            Err(BackwardError::StepDependsOnCoordinates)
        );
    }
    for step in [expr("0"), expr("-1/4"), expr("-1-h^2")] {
        assert_eq!(
            modified_gradient_flow(&f, &states, &step),
            Err(BackwardError::NonPositiveStep)
        );
    }
    assert!(matches!(
        implicit_regularizer(&Expr::apply("unknown_objective", [expr("x")]), &states),
        Err(BackwardError::Differentiation(_))
    ));
    for lambda in [expr("2"), expr("3")] {
        assert_eq!(
            quadratic_flow_rate(&lambda, &expr("1/2")),
            Err(BackwardError::NonPositiveMultiplier)
        );
    }
}

#[test]
fn sgd_checks_autonomy_and_uses_sde_shape_validation() {
    let x = Symbol::new("x");
    let t = Symbol::new("t");
    let states = [x.clone()];
    let objective = expr("x^2");
    let h = expr("h");
    let factor = SymbolicExprMatrix::identity(1).unwrap();
    assert_eq!(
        modified_sgd(&expr("x*t"), &states, &h, t.clone(), &factor),
        Err(BackwardError::TimeDependentObjective)
    );
    assert_eq!(
        modified_sgd(&objective, &states, &expr("t"), t.clone(), &factor),
        Err(BackwardError::StepDependsOnCoordinates)
    );
    let state_guarded_zero =
        Expr::integer(0).with_domain_condition(DomainCondition::NonZero(expr("x")));
    for entry in [expr("x"), expr("t"), state_guarded_zero] {
        let varying = SymbolicExprMatrix::from_rows(vec![vec![entry]]).unwrap();
        assert_eq!(
            modified_sgd(&objective, &states, &h, t.clone(), &varying),
            Err(BackwardError::CoordinateDependentNoise)
        );
    }
    assert_eq!(
        modified_sgd(&Expr::integer(0), &states, &h, x, &factor),
        Err(BackwardError::Sde(SdeError::InvalidCoordinates))
    );
    assert!(matches!(
        modified_sgd(
            &objective,
            &states,
            &h,
            t,
            &SymbolicExprMatrix::identity(2).unwrap()
        ),
        Err(BackwardError::Sde(SdeError::Shape {
            states: 1,
            rows: 2,
            ..
        }))
    ));
}

fn expr(source: &str) -> Expr {
    parse_expr(source).unwrap_or_else(|error| panic!("invalid test expression {source:?}: {error}"))
}

fn assert_identity(actual: &Expr, expected: &Expr) {
    let residual = Expr::add([
        actual.clone(),
        Expr::mul([Expr::integer(-1), expected.clone()]),
    ]);
    let expanded = residual.expand().unwrap();
    assert!(
        expanded.is_zero(),
        "{actual} != {expected}; residual: {expanded}"
    );
}

fn positive_condition(value: &Expr) -> DomainCondition {
    DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [value.clone()])
}
