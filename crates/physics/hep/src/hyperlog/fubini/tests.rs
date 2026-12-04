use super::*;

#[test]
fn lookahead_prefers_fewer_new_factors_and_honors_ties() {
    let [x, y] = ["x", "y"].map(Expr::symbol);
    let x_plus_y = Expr::add([x.clone(), y]);
    let input = [
        polynomial(Expr::mul([
            Expr::add([x.clone(), Expr::integer(1)]),
            Expr::add([x, Expr::integer(2)]),
        ])),
        polynomial(x_plus_y.clone()),
        polynomial(Expr::add([x_plus_y, Expr::integer(1)])),
    ];
    let variables = ["x", "y"].map(Symbol::new);
    let first = |input: &[Polynomial]| {
        let report =
            find_linear_integration_order(input, &variables, &LinearReducibilityOptions::default())
                .unwrap();
        let LinearOrder::Reducible { order, .. } = report.order else {
            panic!("expected a linear order")
        };
        order[0].clone()
    };
    assert_eq!(first(&input), variables[1]);
    assert_eq!(first(&input[1..2]), variables[0]);
}

#[test]
fn panzer_example_changes_order_and_splits_resultant() {
    // Panzer, arXiv:1403.3385, Eq. (4.2).
    let [x, y, z] = ["x", "y", "z"].map(Expr::symbol);
    let x_plus_one = Expr::add([x.clone(), Expr::integer(1)]);
    let input = [
        polynomial(Expr::add([
            Expr::pow(x_plus_one.clone(), 2).unwrap(),
            y.clone(),
        ])),
        polynomial(Expr::add([y, Expr::pow(z.clone(), 2).unwrap()])),
    ];
    let variables = ["x", "y"].map(Symbol::new);
    let report =
        find_linear_integration_order(&input, &variables, &LinearReducibilityOptions::default())
            .unwrap();
    let LinearOrder::Reducible {
        order,
        stage_alphabets,
    } = report.order
    else {
        panic!("expected a linear order")
    };
    assert_eq!(order, [variables[1].clone(), variables[0].clone()]);
    assert_eq!(stage_alphabets.len(), 2);
    assert_eq!(stage_alphabets[1].len(), 4);
    for factor in [
        x_plus_one.clone(),
        z.clone(),
        Expr::add([x_plus_one.clone(), z.clone()]),
        Expr::add([x_plus_one, Expr::mul([Expr::integer(-1), z])]),
    ] {
        assert!(stage_alphabets[1].contains(&polynomial(factor)));
    }
}

#[test]
fn obstruction_is_exact_and_distinct_from_each_work_limit() {
    let [x, y] = ["x", "y"].map(Expr::symbol);
    let nonlinear = Expr::add([Expr::pow(x, 2).unwrap(), Expr::integer(1)]);
    let input = [polynomial(Expr::add([nonlinear.clone(), y]))];
    let [x, y] = ["x", "y"].map(Symbol::new);
    let variables = [x.clone(), y.clone()];
    let mut options = LinearReducibilityOptions::default();
    let report = find_linear_integration_order(&input, &variables, &options).unwrap();
    assert_eq!(
        report.order,
        LinearOrder::Obstructed {
            best_prefix: vec![y],
            remaining_variables: vec![x],
            obstructing_polynomials: vec![polynomial(nonlinear)],
        }
    );
    options.max_graph_projections = 0;
    let failure = find_linear_integration_order(&input, &variables, &options).unwrap_err();
    assert!(matches!(
        failure,
        LinearReducibilityError::ProjectionBudgetExhausted { limit: 0 }
    ));
    options.max_search_states = 1;
    let failure = find_linear_integration_order(&input, &variables, &options).unwrap_err();
    assert!(matches!(
        failure,
        LinearReducibilityError::SearchBudgetExhausted { limit: 1 }
    ));
    options.max_search_states = 2;
    options.max_graph_projections = 1;
    options.factorization_limits.univariate.max_degree = 1;
    let failure = find_linear_integration_order(&input, &variables, &options).unwrap_err();
    assert!(matches!(
        failure,
        LinearReducibilityError::FactorizationBudgetExhausted { .. }
    ));
}

#[test]
fn fubini_intersects_vertices_without_intersecting_edge_certificates() {
    let [x, y, a, b] = ["x", "y", "a", "b"].map(|name| polynomial(Expr::symbol(name)));
    let options = LinearReducibilityOptions::default();
    let left = CompatibilityGraph::complete(&[x.clone(), y.clone(), a], &options).unwrap();
    let right = CompatibilityGraph::complete(&[x.clone(), y.clone(), b], &options).unwrap();
    let common = CompatibilityGraph::complete(&[x, y], &options).unwrap();
    let state = ReductionState::new(BTreeSet::from([Rc::new(left), Rc::new(right)])).unwrap();
    assert_eq!(
        state.alphabet.polynomials(),
        common.polynomials().cloned().collect::<Vec<_>>()
    );
    assert_eq!(state.routes, BTreeSet::from([Rc::new(common)]));
}
#[test]
fn empty_bounds_do_not_consume_exponential_subset_work() {
    let variables = (0..20)
        .map(|i| Symbol::new(format!("x{i}")))
        .collect::<Vec<_>>();
    let options = LinearReducibilityOptions {
        max_search_states: 1,
        max_graph_projections: 0,
        ..Default::default()
    };
    let report = find_linear_integration_order(&[], &variables, &options).unwrap();
    assert_eq!(report.explored_states, 1);
    assert_eq!(
        report.order,
        LinearOrder::Reducible {
            order: variables,
            stage_alphabets: vec![Vec::new(); 20]
        }
    );
}

#[test]
fn projective_search_tries_another_chart_after_an_exact_obstruction() {
    let [x, y] = ["x1", "x2"].map(Expr::symbol);
    let p = polynomial(Expr::add([Expr::pow(x, 2).unwrap(), y.clone()]));
    let one = Polynomial::one();
    let parameters = [Symbol::new("x1"), Symbol::new("x2")];
    let (report, components) = reduce_projective_charts(
        [&p, &one],
        &[&parameters[0], &parameters[1]],
        [true, false],
        &LinearReducibilityOptions::default(),
    )
    .unwrap();
    assert_eq!(components[0], polynomial(Expr::add([Expr::integer(1), y])));
    let LinearOrder::Reducible { order, .. } = report.order else {
        panic!("expected a linear alternative chart")
    };
    assert_eq!(order, [Symbol::new("x2")]);
}

#[test]
fn power_product_only_requires_second_symanzik_when_used() {
    let graph = FeynmanGraph::tadpole(Expr::integer(0));
    let symanzik = graph.symanzik(symbolic_cut_invariant).unwrap();
    let options = LinearReducibilityOptions::default();
    let (_, expression) =
        analyze_projective_power_product(&symanzik, [-1, 0].map(BigInt::from), &options).unwrap();
    assert_eq!(expression, Expr::integer(1));
    assert!(matches!(
        analyze_projective_power_product(&symanzik, [-1, -1].map(BigInt::from), &options),
        Err(LinearReducibilityError::VanishingGraphPolynomial)
    ));
}

#[test]
fn graph_projection_omits_gauge_and_reports_quadratic_sunrise() {
    let options = LinearReducibilityOptions::default();
    let triangle = FeynmanGraph::massless_triangle(Expr::integer(-1));
    let report = analyze_graph_linear_reducibility(&triangle, &options).unwrap();
    let LinearOrder::Reducible {
        order,
        stage_alphabets,
    } = report.order
    else {
        panic!("expected reducible triangle")
    };
    assert_eq!(order, ["x1", "x2"].map(Symbol::new));
    assert!(
        stage_alphabets
            .iter()
            .flatten()
            .all(|polynomial| !polynomial.variables().contains(&Symbol::new("x3")))
    );
    let sunrise = FeynmanGraph::massive_sunrise(Expr::integer(1), Expr::integer(-1));
    let report = analyze_graph_linear_reducibility(&sunrise, &options).unwrap();
    let LinearOrder::Obstructed {
        best_prefix,
        remaining_variables,
        obstructing_polynomials,
    } = report.order
    else {
        panic!("expected an obstruction for massive sunrise")
    };
    assert!(best_prefix.is_empty());
    assert_eq!(remaining_variables, ["x1", "x2"].map(Symbol::new));
    assert_eq!(obstructing_polynomials.len(), 1);
}

#[test]
fn projective_substitution_merges_and_cancels_equal_monomials() {
    let [x, y] = ["x", "y"].map(Expr::symbol);
    let p = polynomial(Expr::add([
        Expr::pow(x.clone(), 2).unwrap(),
        Expr::mul([x, y.clone()]),
        Expr::mul([Expr::integer(-1), y]),
    ]));
    assert_eq!(
        project_to_one(&p, &Symbol::new("x")).to_expr(),
        Expr::integer(1)
    );
}

#[test]
fn symbolic_cut_labels_are_order_independent_and_unambiguous() {
    let mut graph = FeynmanGraph::new();
    let vertex = graph.add_vertex();
    let [a, b, c, d] =
        ["a", "b_c", "a_b", "c"].map(|name| ExternalLeg::new(vertex, name, Expr::integer(0)));
    assert_eq!(
        symbolic_cut_invariant(&[&a, &b]),
        symbolic_cut_invariant(&[&b, &a])
    );
    assert_ne!(
        symbolic_cut_invariant(&[&a, &b]),
        symbolic_cut_invariant(&[&c, &d])
    );
}

#[test]
fn obstruction_hints_distinguish_candidates_from_unresolved_degree() {
    use crate::hyperlog::rationalize::QuadraticDiscovery;
    use symrs_algebra::RationalFunction;

    let x = Symbol::new("x");
    let t = Symbol::new("t");
    let square = Expr::pow(Expr::symbol("x"), 2).unwrap();
    let cubic = Expr::pow(Expr::symbol("x"), 3).unwrap();
    let input = [
        polynomial(Expr::add([square.clone(), Expr::integer(2)])),
        polynomial(Expr::add([square, Expr::integer(3)])),
        polynomial(Expr::add([cubic, Expr::symbol("x"), Expr::integer(1)])),
    ];
    let report = find_linear_integration_order(
        &input,
        std::slice::from_ref(&x),
        &LinearReducibilityOptions::default(),
    )
    .unwrap();
    let hints = report.order.rationalization_hints(&x, &t).unwrap();
    assert_eq!(hints.len(), 3);
    for hint in hints {
        match hint {
            RationalizationHint::Quadratic {
                polynomial,
                discriminant,
                discovery,
            } => {
                let QuadraticDiscovery::Parametrized(candidate) = discovery else {
                    panic!("expected a candidate for a monic quadratic");
                };
                let expected = if polynomial == &input[0] { -8 } else { -12 };
                assert_eq!(
                    discriminant.as_rational().unwrap().to_integer(),
                    BigInt::from(expected)
                );
                assert_eq!(
                    candidate.radicand(),
                    &RationalFunction::from_polynomial(polynomial.clone())
                );
                assert_eq!(
                    candidate.pullback(candidate.radicand()).unwrap(),
                    candidate.root_map().pow(2).unwrap()
                );
            }
            RationalizationHint::HigherDegree { polynomial, degree } => {
                assert_eq!(polynomial, &input[2]);
                assert_eq!(degree, 3);
            }
        }
    }
    assert!(
        report
            .order
            .rationalization_hints(&t, &Symbol::new("u"))
            .unwrap()
            .is_empty()
    );
}

fn polynomial(expr: Expr) -> Polynomial {
    Polynomial::from_expr(&expr).unwrap()
}
