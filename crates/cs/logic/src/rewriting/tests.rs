use super::*;

#[test]
fn positions_and_replacement_are_ordered_and_checked() {
    let term = app("f", [app("g", [var("x")]), constant("a")]);
    assert_eq!(
        positions(&term, &limits()).unwrap(),
        [vec![], vec![0], vec![0, 0], vec![1]]
    );
    assert_eq!(term.subterm(&[0, 0]), Some(&var("x")));
    assert_eq!(term.subterm(&[0, 0, 0]), None);
    assert_eq!(
        replace_at(&term, &[0, 0], &constant("b"), &limits()).unwrap(),
        app("f", [app("g", [constant("b")]), constant("a")]),
    );
    assert!(matches!(
        replace_at(&term, &[2], &var("x"), &limits()),
        Err(LogicError::InvalidInput(_))
    ));
}

#[test]
fn simultaneous_substitution_does_not_follow_bindings() {
    let term = app("pair", [var("x"), var("y")]);
    let substitution = BTreeMap::from([("x".into(), var("y")), ("y".into(), constant("a"))]);
    assert_eq!(
        substitute(&term, &substitution, &limits()).unwrap(),
        app("pair", [var("y"), constant("a")])
    );
    let recursive = BTreeMap::from([("x".into(), app("f", [var("x")]))]);
    assert_eq!(
        substitute(&var("x"), &recursive, &limits()).unwrap(),
        app("f", [var("x")])
    );
}

#[test]
fn matching_checks_repeated_captures_and_never_binds_subject_variables() {
    let pattern = app("pair", [var("x"), var("x")]);
    let rigid = app("g", [var("z")]);
    let hits = match_term(
        &pattern,
        &app("pair", [rigid.clone(), rigid.clone()]),
        &limits(),
    )
    .unwrap();
    assert_eq!(hits.unwrap(), BTreeMap::from([("x".into(), rigid.clone())]));
    let mismatch = match_term(&pattern, &app("pair", [rigid, var("z")]), &limits()).unwrap();
    assert_eq!(mismatch, None);
    assert_eq!(
        match_term(&constant("a"), &var("z"), &limits()).unwrap(),
        None
    );
}

#[test]
fn unification_reports_an_idempotent_most_general_solution() {
    let left = app("triple", [var("x"), var("y"), var("keep")]);
    let right = app("triple", [var("y"), app("h", [var("z")]), var("keep")]);
    let unifier = unify(&left, &right, &limits()).unwrap();
    let hz = app("h", [var("z")]);
    assert_eq!(
        unifier,
        BTreeMap::from([("x".into(), hz.clone()), ("y".into(), hz)])
    );
    assert_eq!(
        substitute(&left, &unifier, &limits()).unwrap(),
        substitute(&right, &unifier, &limits()).unwrap(),
    );
    for image in unifier.values() {
        assert_eq!(substitute(image, &unifier, &limits()).unwrap(), *image);
    }
}

#[test]
fn unification_distinguishes_indirect_occurs_check_and_conflicts() {
    let left = app("pair", [var("x"), var("y")]);
    let right = app("pair", [var("y"), app("f", [var("x")])]);
    assert_eq!(
        unify(&left, &right, &limits()),
        Err(UnificationError::OccursCheck {
            variable: "y".into()
        })
    );
    assert_eq!(
        unify(&constant("f"), &app("f", [var("x")]), &limits()),
        Err(UnificationError::SymbolConflict {
            left: "f".into(),
            left_arity: 0,
            right: "f".into(),
            right_arity: 1
        }),
    );
    assert!(matches!(
        unify(&constant("a"), &constant("b"), &limits()),
        Err(UnificationError::SymbolConflict { .. })
    ));
}

#[test]
fn rewrite_instantiation_and_strategy_respect_term_variable_names() {
    let r = rule(
        app("f", [var("x"), var("y")]),
        app("pair", [var("x"), var("y")]),
    );
    let inner = app("f", [var("y"), constant("a")]);
    let outer = app("wrapper", [inner.clone()]);
    assert_eq!(rewrite_at(&outer, &[], &r, &limits()).unwrap(), None);
    assert_eq!(
        rewrite_at(&outer, &[0], &r, &limits()).unwrap(),
        Some(app("wrapper", [app("pair", [var("y"), constant("a")])])),
    );
    assert!(matches!(
        rewrite_at(&outer, &[1], &r, &limits()),
        Err(LogicError::InvalidInput(_))
    ));
    let first = rule(constant("a"), constant("b"));
    let second = rule(constant("a"), constant("c"));
    assert_eq!(
        normalize(&outer, &[r, first, second], &limits()).unwrap(),
        app("wrapper", [app("pair", [var("y"), constant("b")])])
    );
}

#[test]
fn malformed_rules_and_inconsistent_signatures_are_rejected() {
    assert!(matches!(
        Rule::new(&var("x"), &constant("a"), &limits()),
        Err(LogicError::InvalidInput(_))
    ));
    assert!(matches!(
        Rule::new(&app("f", [var("x")]), &var("y"), &limits()),
        Err(LogicError::InvalidInput(_))
    ));
    let f0 = rule(constant("f"), constant("a"));
    let f1 = rule(app("f", [var("x")]), var("x"));
    assert!(matches!(
        critical_pairs(&[f0, f1], &limits()),
        Err(LogicError::InvalidInput(_))
    ));
}

#[test]
fn critical_pairs_rename_apart_and_include_proper_self_overlaps() {
    let r0 = rule(app("f", [var("x")]), constant("b"));
    let r1 = rule(app("f", [app("g", [var("x")])]), constant("c"));
    let hits = critical_pairs(&[r0, r1], &limits()).unwrap();
    assert_eq!(hits.len(), 2);
    assert_eq!((hits[0].outer_rule, hits[0].inner_rule), (0, 1));
    assert!(hits[0].position.is_empty());
    assert_eq!(
        (&hits[0].left, &hits[0].right),
        (&constant("b"), &constant("c"))
    );

    let r = rule(app("f", [app("f", [var("x")])]), app("g", [var("x")]));
    let hits = critical_pairs(&[r], &limits()).unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!((hits[0].outer_rule, hits[0].inner_rule), (0, 0));
    assert_eq!(hits[0].position, [0]);
    let common = var("inner:x");
    assert_eq!(hits[0].left, app("g", [app("f", [common.clone()])]));
    assert_eq!(hits[0].right, app("f", [app("g", [common])]));
}

#[test]
fn critical_pairs_retain_all_distinct_nonvariable_positions() {
    let r0 = rule(app("pair", [constant("a"), constant("a")]), constant("b"));
    let r1 = rule(constant("a"), constant("c"));
    let hits = critical_pairs(&[r0, r1], &limits()).unwrap();
    assert_eq!(
        hits.iter()
            .map(|cp| cp.position.as_slice())
            .collect::<Vec<_>>(),
        [&[0], &[1]]
    );
    assert_eq!(hits[0].right, app("pair", [constant("c"), constant("a")]));
    assert_eq!(hits[1].right, app("pair", [constant("a"), constant("c")]));
}

#[test]
fn certified_confluence_covers_joinable_overlaps_and_nonlinear_variable_peaks() {
    let a = constant("a");
    let fxx = app("f", [var("x"), var("x")]);
    let rules = [
        rule(fxx, a.clone()),
        rule(constant("b"), constant("c")),
        rule(app("f", [constant("b"), constant("b")]), constant("c")),
        rule(a.clone(), constant("c")),
    ];
    let order = ReductionOrder::lpo(&["f", "b", "a", "c"], &limits()).unwrap();
    assert_eq!(
        check_confluence(&rules, &order, &limits()).unwrap(),
        Confluence::Confluent
    );
    assert_eq!(
        normalize(&app("f", [constant("b"), constant("b")]), &rules, &limits()).unwrap(),
        constant("c")
    );
}

#[test]
fn divergent_normal_forms_are_a_witness_even_when_both_peaks_can_join() {
    let rules = [
        rule(constant("a"), constant("b")),
        rule(constant("a"), constant("c")),
        rule(constant("b"), constant("d")),
        rule(constant("b"), constant("e")),
        rule(constant("c"), constant("e")),
    ];
    let order = ReductionOrder::lpo(&["a", "b", "c", "d", "e"], &limits()).unwrap();
    let result = check_confluence(&rules, &order, &limits()).unwrap();
    let Confluence::NonConfluent {
        pair,
        left_normal_form,
        right_normal_form,
    } = result
    else {
        panic!("missing witness")
    };
    assert_eq!((pair.left, pair.right), (constant("b"), constant("c")));
    assert_eq!(
        (left_normal_form, right_normal_form),
        (constant("d"), constant("e"))
    );
}

#[test]
fn confluence_matches_exhaustive_reachability_on_four_constant_dags() {
    const N: usize = 4;
    let symbols = ["a", "b", "c", "d"];
    let order = ReductionOrder::lpo(&symbols, &limits()).unwrap();
    let edges: Vec<_> = (0..N)
        .flat_map(|i| (i + 1..N).map(move |j| (i, j)))
        .collect();
    for mask in 0..(1 << edges.len()) {
        let mut rules = Vec::new();
        let mut reachable = [[false; N]; N];
        let mut terminal = [true; N];
        for (i, row) in reachable.iter_mut().enumerate() {
            row[i] = true;
        }
        for (bit, &(i, j)) in edges.iter().enumerate() {
            if mask & (1 << bit) != 0 {
                terminal[i] = false;
                reachable[i][j] = true;
                rules.push(rule(constant(symbols[i]), constant(symbols[j])));
            }
        }
        for k in 0..N {
            let via = reachable[k];
            for row in &mut reachable {
                if row[k] {
                    for (reaches, edge) in row.iter_mut().zip(via) {
                        *reaches |= edge;
                    }
                }
            }
        }
        let expected = reachable
            .iter()
            .all(|row| row.iter().zip(terminal).filter(|(r, t)| **r && *t).count() == 1);
        let verdict = check_confluence(&rules, &order, &limits()).unwrap();
        assert_eq!(
            matches!(verdict, Confluence::Confluent),
            expected,
            "edge mask {mask:#b}"
        );
        if let Confluence::NonConfluent {
            pair,
            left_normal_form,
            right_normal_form,
        } = verdict
        {
            let index = |term: &Term| {
                symbols
                    .iter()
                    .position(|name| constant(name) == *term)
                    .unwrap()
            };
            let source = index(rules[pair.outer_rule].lhs());
            let left = index(&left_normal_form);
            let right = index(&right_normal_form);
            assert_ne!(left, right);
            assert!(terminal[left] && terminal[right]);
            assert!(reachable[source][left] && reachable[source][right]);
        }
    }
}

#[test]
fn limits_fail_closed_on_looping_and_expanding_reductions() {
    let small = LogicLimits {
        max_steps: 128,
        ..limits()
    };
    let a = constant("a");
    let looping = rule(a.clone(), a.clone());
    assert!(matches!(
        normalize(&a, std::slice::from_ref(&looping), &small),
        Err(LogicError::LimitExceeded("work steps"))
    ));
    let order = ReductionOrder::lpo(&["a"], &limits()).unwrap();
    assert!(matches!(
        check_confluence(&[looping], &order, &limits()),
        Err(LogicError::InvalidInput(_))
    ));
    let duplication = rule(app("f", [var("x")]), app("g", [var("x"), var("x")]));
    let subject = app("f", [app("h", [a])]);
    let small = LogicLimits {
        max_nodes: 4,
        ..limits()
    };
    assert!(matches!(
        normalize(&subject, &[duplication], &small),
        Err(LogicError::LimitExceeded("structure size"))
    ));
}

#[test]
fn limits_bound_expanded_unifiers_not_only_input_depth() {
    let x = var("x");
    let y = var("y");
    let left = app("pair", [x, y.clone()]);
    let right = app("pair", [app("f", [y]), app("g", [constant("a")])]);
    let shallow = LogicLimits {
        max_depth: 2,
        ..limits()
    };
    let deeper_left = app("pair", [var("x"), var("y"), var("z")]);
    let deeper_right = app(
        "pair",
        [
            app("f", [var("y")]),
            app("g", [var("z")]),
            app("h", [constant("a")]),
        ],
    );
    assert!(matches!(
        unify(&left, &right, &shallow),
        Err(UnificationError::Logic(LogicError::LimitExceeded("depth")))
    ));
    let depth_three = LogicLimits {
        max_depth: 3,
        ..limits()
    };
    assert!(matches!(
        unify(&deeper_left, &deeper_right, &depth_three),
        Err(UnificationError::Logic(LogicError::LimitExceeded("depth")))
    ));
}

fn limits() -> LogicLimits {
    LogicLimits::default()
}

fn var(name: &str) -> Term {
    Term::Var(name.into())
}

fn constant(name: &str) -> Term {
    Term::App(name.into(), vec![])
}

fn app<const N: usize>(name: &str, terms: [Term; N]) -> Term {
    Term::App(name.into(), Vec::from(terms))
}

fn rule(lhs: Term, rhs: Term) -> Rule {
    Rule::new(&lhs, &rhs, &limits()).unwrap()
}
