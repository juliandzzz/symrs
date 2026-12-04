use symrs_core::{DomainCondition, Expr, Symbol};

use super::{KktError, MAX_KKT_DIMENSION, MultipleShooting, NlpProblem, ShootingStage};

#[test]
fn kkt_retains_sign_requirements_and_residual_order() {
    let x = Expr::symbol("x");
    let y = Expr::symbol("y");
    let lambda = Expr::symbol("lambda");
    let mu = Expr::symbol("mu");
    let h = Expr::add([x.clone(), y.clone(), Expr::integer(-3)]);
    let g = Expr::add([Expr::pow(x.clone(), 2).unwrap(), scale(-1, y.clone())]);
    let objective = Expr::add([
        Expr::pow(x.clone(), 2).unwrap(),
        scale(3, Expr::pow(y.clone(), 2).unwrap()),
    ]);
    let problem = NlpProblem::new(
        symbols(["x", "y"]),
        objective.clone(),
        vec![h.clone()],
        vec![g.clone()],
    )
    .unwrap();
    let kkt = problem.kkt(&symbols(["lambda"]), &symbols(["mu"])).unwrap();
    let complementarity = Expr::mul([mu.clone(), g.clone()]);
    assert_eq!(
        kkt.lagrangian(),
        &Expr::add([
            objective,
            Expr::mul([lambda.clone(), h.clone()]),
            complementarity.clone()
        ])
    );
    assert_eq!(kkt.variables(), &symbols(["x", "y", "lambda", "mu"]));
    assert_eq!(kkt.inequalities(), &[g]);
    assert_eq!(kkt.inequality_multipliers(), &symbols(["mu"]));
    assert_eq!(
        kkt.residual(),
        &[
            Expr::add([
                scale(2, x.clone()),
                lambda.clone(),
                scale(2, Expr::mul([mu.clone(), x]))
            ]),
            Expr::add([scale(6, y), lambda, scale(-1, mu)]),
            h,
            complementarity,
        ]
    );
    let jacobian = kkt.jacobian().unwrap();
    assert_eq!(jacobian.pattern().row_offsets(), &[0, 3, 6, 8, 11]);
    assert_eq!(
        jacobian.pattern().column_indices(),
        &[0, 2, 3, 1, 2, 3, 0, 1, 0, 1, 3]
    );
    let hessian = kkt.lagrangian_hessian().unwrap();
    assert_eq!(hessian.pattern().row_offsets(), &[0, 1, 2]);
    assert_eq!(hessian.pattern().column_indices(), &[0, 1]);
}

#[test]
fn rejects_capture_in_objective_root_guard_and_bad_multiplier_shapes() {
    let guard = DomainCondition::NonZero(Expr::symbol("lambda"));
    let objective = Expr::add([Expr::symbol("x"), Expr::integer(2)]).with_domain_condition(guard);
    let problem =
        NlpProblem::new(symbols(["x"]), objective, vec![Expr::symbol("x")], vec![]).unwrap();
    assert!(matches!(
        problem.kkt(&[], &[]),
        Err(KktError::Shape {
            quantity: "equality multipliers",
            ..
        })
    ));
    assert!(matches!(
        problem.kkt(&symbols(["x"]), &[]),
        Err(KktError::DuplicateSymbol(_))
    ));
    assert!(matches!(
        problem.kkt(&symbols(["lambda"]), &[]),
        Err(KktError::MultiplierInProblem(_))
    ));
    let large = vec![Symbol::new("x"); MAX_KKT_DIMENSION + 1];
    assert!(matches!(
        NlpProblem::new(large, Expr::integer(0), vec![], vec![]),
        Err(KktError::ResourceLimit { .. })
    ));
}

#[test]
fn invalid_shooting_stage_leaves_the_previous_state_available() {
    let mut shooting =
        MultipleShooting::new(symbols(["x0"]), vec![Expr::symbol("p")], symbols(["p"])).unwrap();
    let stage = ShootingStage::new(
        symbols(["u0"]),
        symbols(["x1"]),
        vec![Expr::symbol("x1")],
        Expr::integer(0),
    );
    assert!(matches!(
        shooting.push_stage(stage),
        Err(KktError::NonlocalSymbol {
            quantity: "transition",
            ..
        })
    ));
    let duplicate = ShootingStage::new(
        symbols(["p"]),
        symbols(["x1"]),
        vec![Expr::symbol("x0")],
        Expr::integer(0),
    );
    assert!(matches!(
        shooting.push_stage(duplicate),
        Err(KktError::DuplicateSymbol(_))
    ));
    let wrong_dimension = ShootingStage::new(
        symbols(["u0"]),
        vec![],
        vec![Expr::symbol("x0")],
        Expr::integer(0),
    );
    assert!(matches!(
        shooting.push_stage(wrong_dimension),
        Err(KktError::Shape {
            quantity: "next state",
            ..
        })
    ));
    let x0 = Expr::symbol("x0");
    let u0 = Expr::symbol("u0");
    let x1 = Expr::symbol("x1");
    let transition = Expr::add([x0, u0.clone(), Expr::symbol("p")]);
    shooting
        .push_stage(ShootingStage::new(
            symbols(["u0"]),
            symbols(["x1"]),
            vec![transition.clone()],
            u0.clone(),
        ))
        .unwrap();
    let guard = DomainCondition::NonZero(u0.clone());
    assert!(matches!(
        shooting.clone().build(x1.with_domain_condition(guard)),
        Err(KktError::NonlocalSymbol {
            quantity: "terminal cost",
            ..
        })
    ));
    let problem = shooting.build(x1.clone()).unwrap();
    assert_eq!(problem.variables(), &symbols(["x0", "u0", "x1"]));
    assert_eq!(problem.objective(), &Expr::add([u0, x1.clone()]));
    assert_eq!(
        problem.equalities(),
        &[
            Expr::add([Expr::symbol("x0"), scale(-1, Expr::symbol("p"))]),
            Expr::add([x1, scale(-1, transition)]),
        ]
    );
}

fn symbols<const N: usize>(names: [&str; N]) -> Vec<Symbol> {
    names.into_iter().map(Symbol::new).collect()
}

fn scale(coefficient: i64, value: Expr) -> Expr {
    Expr::mul([Expr::integer(coefficient), value])
}
