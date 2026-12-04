use super::*;
use crate::math::assumptions::MAX_ASSUMPTION_FACTS;
use crate::{DomainCondition, ExprError, substitute};
use std::collections::HashMap;

fn assumptions_with_unrelated_positive_facts(count: usize) -> Assumptions {
    let mut assumptions = Assumptions::new();
    for index in 0..count {
        assumptions = assumptions
            .with_assumption(Predicate::positive(Expr::symbol(format!("u{index}"))), true)
            .expect("unrelated positive facts remain consistent");
    }
    assumptions
}

fn four_branch_equation(roots: [i64; 4]) -> Piecewise {
    let x = Expr::symbol("x");
    let value = |root: i64| Expr::add([x.clone(), Expr::integer(-root)]);
    Piecewise::new(
        [
            (value(roots[0]), Predicate::positive(Expr::symbol("p"))),
            (value(roots[1]), Predicate::positive(Expr::symbol("q"))),
            (value(roots[2]), Predicate::positive(Expr::symbol("r"))),
        ],
        Some(value(roots[3])),
    )
    .expect("four bounded outcomes")
}

#[test]
fn equation_solver_errors_on_truncation_at_the_assumption_limit_boundary() {
    let piecewise = four_branch_equation([1, 2, 3, 4]);
    let variable = Symbol::new("x");
    let expected = [
        Expr::integer(1),
        Expr::integer(2),
        Expr::integer(3),
        Expr::integer(4),
    ];

    let empty_roots =
        solve_piecewise_polynomial_equation(&piecewise, &variable, &Assumptions::new())
            .expect("empty assumptions complete all branches");
    assert_eq!(
        empty_roots
            .iter()
            .map(|root| root.value.clone())
            .collect::<Vec<_>>(),
        expected
    );

    let roots_at_125 = solve_piecewise_polynomial_equation(
        &piecewise,
        &variable,
        &assumptions_with_unrelated_positive_facts(125),
    )
    .expect("125 facts leave enough room to complete refinement");
    assert_eq!(
        roots_at_125
            .iter()
            .map(|root| root.value.clone())
            .collect::<Vec<_>>(),
        expected
    );

    assert_eq!(
        solve_piecewise_polynomial_equation(
            &piecewise,
            &variable,
            &assumptions_with_unrelated_positive_facts(126),
        ),
        Err(PiecewiseEquationError::EvaluationTruncated {
            branch_index: 2,
            source: AssumptionError::ResourceLimit {
                limit: MAX_ASSUMPTION_FACTS,
            },
        })
    );
}

#[test]
fn solver_errors_on_truncation_even_when_prefix_covers_all_root_values() {
    let piecewise = four_branch_equation([1, 1, 1, 1]);
    let assumptions = assumptions_with_unrelated_positive_facts(126);
    let expected_value = Expr::add([Expr::symbol("x"), Expr::integer(-1)]);
    let PiecewiseEvaluation::Conditional { branches } = piecewise.evaluate(&assumptions) else {
        panic!("bounded path refinement should expose the legacy prefix");
    };
    assert_eq!(branches.len(), 2);
    assert!(branches.iter().all(|branch| matches!(
        &branch.result,
        UnresolvedBranchResult::Defined(value) if value == &expected_value
    )));
    assert!(
        piecewise
            .branches()
            .iter()
            .all(|branch| branch.value == expected_value)
    );
    assert_eq!(piecewise.default(), Some(&expected_value));

    assert!(matches!(
        solve_piecewise_polynomial_equation(&piecewise, &Symbol::new("x"), &assumptions),
        Err(PiecewiseEquationError::EvaluationTruncated { .. })
    ));
}

#[test]
fn direct_evaluate_keeps_conditional_prefix_when_path_refinement_truncates() {
    let piecewise = four_branch_equation([1, 2, 3, 4]);
    let assumptions = assumptions_with_unrelated_positive_facts(126);
    let p = Predicate::positive(Expr::symbol("p"));
    let q = Predicate::positive(Expr::symbol("q"));
    let value_1 = Expr::add([Expr::symbol("x"), Expr::integer(-1)]);
    let value_2 = Expr::add([Expr::symbol("x"), Expr::integer(-2)]);

    assert_eq!(
        piecewise.evaluate(&assumptions),
        PiecewiseEvaluation::Conditional {
            branches: vec![
                UnresolvedPiecewiseBranch {
                    branch_index: Some(0),
                    path_conditions: vec![BranchCondition {
                        predicate: p.clone(),
                        matches: true,
                    }],
                    result: UnresolvedBranchResult::Defined(value_1),
                },
                UnresolvedPiecewiseBranch {
                    branch_index: Some(1),
                    path_conditions: vec![
                        BranchCondition {
                            predicate: p,
                            matches: false,
                        },
                        BranchCondition {
                            predicate: q,
                            matches: true,
                        },
                    ],
                    result: UnresolvedBranchResult::Defined(value_2),
                },
            ],
        }
    );
}

#[test]
fn first_true_branch_wins_and_default_covers_the_remaining_path() {
    let piecewise = Piecewise::new(
        [
            (Expr::integer(11), Predicate::positive(Expr::integer(2))),
            (Expr::integer(22), Predicate::positive(Expr::integer(1))),
        ],
        Some(Expr::integer(33)),
    )
    .expect("bounded branches");
    let result = piecewise.evaluate(&Assumptions::new());
    assert!(matches!(
        result,
        PiecewiseEvaluation::Selected {
            branch_index: Some(0),
            value,
            ..
        } if value == Expr::integer(11)
    ));

    let negative_only = Piecewise::new(
        [(Expr::integer(4), Predicate::negative(Expr::integer(1)))],
        Some(Expr::integer(7)),
    )
    .expect("bounded branches");
    assert!(matches!(
        negative_only.evaluate(&Assumptions::new()),
        PiecewiseEvaluation::Selected {
            branch_index: None,
            value,
            ..
        } if value == Expr::integer(7)
    ));
}

#[test]
fn unknown_branch_preserves_order_and_explicit_coverage() {
    let x = Expr::symbol("x");
    let condition = Predicate::positive(x);
    let with_default = Piecewise::new(
        [(Expr::integer(1), condition.clone())],
        Some(Expr::integer(0)),
    )
    .expect("bounded branches");
    let PiecewiseEvaluation::Conditional { branches } = with_default.evaluate(&Assumptions::new())
    else {
        panic!("unknown condition should remain conditional");
    };
    assert_eq!(branches.len(), 2);
    assert_eq!(branches[0].branch_index, Some(0));
    assert_eq!(
        branches[0].path_conditions,
        [BranchCondition {
            predicate: condition.clone(),
            matches: true,
        }]
    );
    assert_eq!(branches[1].branch_index, None);
    assert_eq!(
        branches[1].path_conditions,
        [BranchCondition {
            predicate: condition.clone(),
            matches: false,
        }]
    );
    assert!(matches!(
        branches[1].result,
        UnresolvedBranchResult::Defined(_)
    ));

    let without_default =
        Piecewise::new([(Expr::integer(1), condition)], None).expect("bounded branches");
    let PiecewiseEvaluation::Conditional { branches } =
        without_default.evaluate(&Assumptions::new())
    else {
        panic!("unknown condition should remain conditional");
    };
    assert_eq!(branches.len(), 2);
    assert_eq!(branches[1].result, UnresolvedBranchResult::Undefined);
}

#[test]
fn repeated_unknown_condition_never_emits_a_contradictory_path() {
    let p = Predicate::positive(Expr::symbol("x"));
    let piecewise = Piecewise::new(
        [
            (Expr::integer(10), p.clone()),
            (Expr::integer(20), p.clone()),
        ],
        Some(Expr::integer(30)),
    )
    .expect("bounded branches");

    assert_eq!(
        piecewise.evaluate(&Assumptions::new()),
        PiecewiseEvaluation::Conditional {
            branches: vec![
                UnresolvedPiecewiseBranch {
                    branch_index: Some(0),
                    path_conditions: vec![BranchCondition {
                        predicate: p.clone(),
                        matches: true,
                    }],
                    result: UnresolvedBranchResult::Defined(Expr::integer(10)),
                },
                UnresolvedPiecewiseBranch {
                    branch_index: None,
                    path_conditions: vec![
                        BranchCondition {
                            predicate: p.clone(),
                            matches: false,
                        },
                        BranchCondition {
                            predicate: p,
                            matches: false,
                        },
                    ],
                    result: UnresolvedBranchResult::Defined(Expr::integer(30)),
                },
            ],
        }
    );
}

#[test]
fn repeated_unknown_condition_is_unreachable_without_a_default() {
    let p = Predicate::positive(Expr::symbol("x"));
    let piecewise = Piecewise::new(
        [
            (Expr::integer(10), p.clone()),
            (Expr::integer(20), p.clone()),
        ],
        None,
    )
    .expect("bounded branches");
    let PiecewiseEvaluation::Conditional { branches } = piecewise.evaluate(&Assumptions::new())
    else {
        panic!("the first unknown test should retain a conditional result");
    };

    assert_eq!(
        branches,
        vec![
            UnresolvedPiecewiseBranch {
                branch_index: Some(0),
                path_conditions: vec![BranchCondition {
                    predicate: p.clone(),
                    matches: true,
                }],
                result: UnresolvedBranchResult::Defined(Expr::integer(10)),
            },
            UnresolvedPiecewiseBranch {
                branch_index: None,
                path_conditions: vec![
                    BranchCondition {
                        predicate: p.clone(),
                        matches: false,
                    },
                    BranchCondition {
                        predicate: p,
                        matches: false,
                    },
                ],
                result: UnresolvedBranchResult::Undefined,
            },
        ]
    );
    assert!(!branches.iter().any(|branch| branch.branch_index == Some(1)));
}

#[test]
fn distinct_unknown_conditions_keep_both_ordered_alternatives() {
    let p = Predicate::positive(Expr::symbol("x"));
    let q = Predicate::positive(Expr::symbol("y"));
    let piecewise = Piecewise::new(
        [
            (Expr::integer(10), p.clone()),
            (Expr::integer(20), q.clone()),
        ],
        Some(Expr::integer(30)),
    )
    .expect("bounded branches");

    assert_eq!(
        piecewise.evaluate(&Assumptions::new()),
        PiecewiseEvaluation::Conditional {
            branches: vec![
                UnresolvedPiecewiseBranch {
                    branch_index: Some(0),
                    path_conditions: vec![BranchCondition {
                        predicate: p.clone(),
                        matches: true,
                    }],
                    result: UnresolvedBranchResult::Defined(Expr::integer(10)),
                },
                UnresolvedPiecewiseBranch {
                    branch_index: Some(1),
                    path_conditions: vec![
                        BranchCondition {
                            predicate: p.clone(),
                            matches: false,
                        },
                        BranchCondition {
                            predicate: q.clone(),
                            matches: true,
                        },
                    ],
                    result: UnresolvedBranchResult::Defined(Expr::integer(20)),
                },
                UnresolvedPiecewiseBranch {
                    branch_index: None,
                    path_conditions: vec![
                        BranchCondition {
                            predicate: p,
                            matches: false,
                        },
                        BranchCondition {
                            predicate: q,
                            matches: false,
                        },
                    ],
                    result: UnresolvedBranchResult::Defined(Expr::integer(30)),
                },
            ],
        }
    );
}

#[test]
fn refined_false_path_selects_a_known_true_continuation() {
    let x = Expr::symbol("x");
    let positive = Predicate::positive(x.clone());
    let nonpositive = Predicate::nonpositive(x);
    let piecewise = Piecewise::new(
        [
            (Expr::integer(10), positive.clone()),
            (Expr::integer(20), nonpositive.clone()),
            (Expr::integer(30), nonpositive.clone()),
        ],
        Some(Expr::integer(40)),
    )
    .expect("bounded branches");

    // The overall result remains conditional because positive(x) may hold;
    // on its false continuation, nonpositive(x) is known true and selected.
    assert_eq!(
        piecewise.evaluate(&Assumptions::new()),
        PiecewiseEvaluation::Conditional {
            branches: vec![
                UnresolvedPiecewiseBranch {
                    branch_index: Some(0),
                    path_conditions: vec![BranchCondition {
                        predicate: positive.clone(),
                        matches: true,
                    }],
                    result: UnresolvedBranchResult::Defined(Expr::integer(10)),
                },
                UnresolvedPiecewiseBranch {
                    branch_index: Some(1),
                    path_conditions: vec![
                        BranchCondition {
                            predicate: positive,
                            matches: false,
                        },
                        BranchCondition {
                            predicate: nonpositive,
                            matches: true,
                        },
                    ],
                    result: UnresolvedBranchResult::Defined(Expr::integer(20)),
                },
            ],
        }
    );

    let known_false = Assumptions::new()
        .with_assumption(Predicate::positive(Expr::symbol("x")), false)
        .expect("refined false path");
    assert_eq!(
        piecewise.evaluate(&known_false),
        PiecewiseEvaluation::Selected {
            branch_index: Some(1),
            value: Expr::integer(20),
            path_conditions: vec![
                BranchCondition {
                    predicate: Predicate::positive(Expr::symbol("x")),
                    matches: false,
                },
                BranchCondition {
                    predicate: Predicate::nonpositive(Expr::symbol("x")),
                    matches: true,
                },
            ],
        }
    );
}

#[test]
fn selected_guarded_division_keeps_domain_for_safe_substitution() {
    let x = Expr::symbol("x");
    let inverse = Expr::pow(x.clone(), -1).expect("symbolic inverse");
    let piecewise = Piecewise::new(
        [(inverse, Predicate::positive(x.clone()))],
        Some(Expr::integer(0)),
    )
    .expect("bounded branches");
    let mut assumptions = Assumptions::new();
    assumptions
        .assume(Predicate::positive(x.clone()), true)
        .expect("positive assumption");
    let PiecewiseEvaluation::Selected { value, .. } = piecewise.evaluate(&assumptions) else {
        panic!("assumption should select the first branch");
    };
    assert!(
        value
            .domain_conditions()
            .contains(&DomainCondition::NonZero(x.clone()))
    );
    assert_eq!(
        substitute(&value, &HashMap::from([(x, Expr::integer(0))])),
        Err(ExprError::UndefinedZeroPower)
    );
}

#[test]
fn equation_solver_consumes_piecewise_paths_and_filters_rational_roots() {
    let x = Expr::symbol("x");
    let x_symbol = Symbol::new("x");
    let piecewise = Piecewise::new(
        [(
            Expr::add([x.clone(), Expr::integer(-1)]),
            Predicate::positive(x.clone()),
        )],
        Some(Expr::add([x, Expr::integer(1)])),
    )
    .expect("bounded branches");
    let roots = solve_piecewise_polynomial_equation(&piecewise, &x_symbol, &Assumptions::new())
        .expect("zero-dimensional rational branch equations");
    assert_eq!(roots.len(), 2);
    assert_eq!(roots[0].branch_index, Some(0));
    assert_eq!(roots[0].value, Expr::integer(1));
    assert_eq!(roots[0].certainty, EquationRootCertainty::Certain);
    assert_eq!(roots[1].branch_index, None);
    assert_eq!(roots[1].value, Expr::integer(-1));
    assert_eq!(roots[1].certainty, EquationRootCertainty::Certain);
}

#[test]
fn equation_solver_uses_assumptions_to_select_piecewise_branches() {
    let x = Expr::symbol("x");
    let x_symbol = Symbol::new("x");
    let piecewise = Piecewise::new(
        [(
            Expr::add([x.clone(), Expr::integer(-1)]),
            Predicate::positive(x.clone()),
        )],
        Some(Expr::add([x, Expr::integer(1)])),
    )
    .expect("bounded branches");
    let mut assumptions = Assumptions::new();
    assumptions
        .assume(Predicate::positive(Expr::symbol("x")), true)
        .expect("positive assumption");

    let roots = solve_piecewise_polynomial_equation(&piecewise, &x_symbol, &assumptions)
        .expect("assumption-selected branch");
    assert_eq!(roots.len(), 1);
    assert_eq!(roots[0].branch_index, Some(0));
    assert_eq!(roots[0].value, Expr::integer(1));
    assert_eq!(roots[0].certainty, EquationRootCertainty::Certain);
}

#[test]
fn branch_limit_rejects_the_first_over_limit_item() {
    let x = Expr::symbol("x");
    let branches =
        (0..=MAX_PIECEWISE_BRANCHES).map(|_| (Expr::integer(0), Predicate::positive(x.clone())));
    assert_eq!(
        Piecewise::new(branches, None),
        Err(PiecewiseError::ResourceLimit {
            limit: MAX_PIECEWISE_BRANCHES,
        })
    );
}
