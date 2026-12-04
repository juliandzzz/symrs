use super::*;

#[test]
fn triangle_polynomials_have_known_coefficients() {
    let graph = unit_graph(3, &[(0, 1), (1, 2), (2, 0)]);
    let limits = TcsLimits::default();
    let tutte = tutte_polynomial(&graph, limits).unwrap();
    assert_eq!(tutte.variables(), &[Symbol::new("x"), Symbol::new("y")]);
    assert_eq!(
        terms(&tutte),
        vec![([0, 1], q(1)), ([1, 0], q(1)), ([2, 0], q(1))]
    );
    assert_eq!(
        chromatic_polynomial(&graph, limits).unwrap(),
        poly(&[0, 2, -3, 1])
    );
    assert_eq!(flow_polynomial(&graph, limits).unwrap(), poly(&[-1, 1]));
    assert_eq!(
        all_terminal_reliability_polynomial(&graph, limits).unwrap(),
        poly(&[0, 0, 3, -2])
    );
    assert_eq!(
        matching_polynomial(&graph, limits).unwrap(),
        poly(&[0, -3, 0, 1])
    );
}

#[test]
fn edge_weights_are_ignored_and_multigraph_factors_are_retained() {
    let graph = WeightedGraph::new(
        6,
        vec![
            (0, 1, q(0)),
            (1, 0, q(-1)),
            (1, 2, BigRational::new(2.into(), 5.into())),
            (4, 5, q(3)),
            (2, 2, q(0)),
        ],
    )
    .unwrap();
    let limits = TcsLimits::default();
    // A parallel pair, two bridges, a loop and an isolate give x²y(x+y).
    let tutte = tutte_polynomial(&graph, limits).unwrap();
    assert_eq!(terms(&tutte), vec![([2, 2], q(1)), ([3, 1], q(1))]);
    assert!(chromatic_polynomial(&graph, limits).unwrap().is_zero());
    assert!(flow_polynomial(&graph, limits).unwrap().is_zero());
    assert!(
        all_terminal_reliability_polynomial(&graph, limits)
            .unwrap()
            .is_zero()
    );
    assert_eq!(
        matching_polynomial(&graph, limits).unwrap(),
        poly(&[0, 0, 3, 0, -4, 0, 1])
    );
}

#[test]
fn isolated_vertices_and_loops_have_their_declared_conventions() {
    let limits = TcsLimits::default();
    for order in 0..=2 {
        let graph = unit_graph(order, &[]);
        let tutte = tutte_polynomial(&graph, limits).unwrap();
        assert_eq!(terms(&tutte), vec![([0, 0], q(1))]);
        let monomial = UniPolynomial::monomial(order, q(1));
        assert_eq!(chromatic_polynomial(&graph, limits).unwrap(), monomial);
        assert_eq!(flow_polynomial(&graph, limits).unwrap(), poly(&[1]));
        assert_eq!(
            all_terminal_reliability_polynomial(&graph, limits).unwrap(),
            poly(&[i64::from(order <= 1)])
        );
        assert_eq!(matching_polynomial(&graph, limits).unwrap(), monomial);
    }
    let graph = unit_graph(1, &[(0, 0), (0, 0)]);
    assert_eq!(
        terms(&tutte_polynomial(&graph, limits).unwrap()),
        vec![([0, 2], q(1))]
    );
    assert_eq!(flow_polynomial(&graph, limits).unwrap(), poly(&[1, -2, 1]));
    assert_eq!(
        all_terminal_reliability_polynomial(&graph, limits).unwrap(),
        poly(&[1])
    );
    assert_eq!(matching_polynomial(&graph, limits).unwrap(), poly(&[0, 1]));
}

#[test]
fn reliability_ignores_loops_but_not_parallel_failures() {
    let graph = unit_graph(3, &[(0, 1), (0, 1), (1, 2), (1, 1)]);
    // The bridge survives and at least one of the parallel edges survives.
    let reliability = all_terminal_reliability_polynomial(&graph, TcsLimits::default()).unwrap();
    assert_eq!(reliability, poly(&[0, 0, 2, -1]));
}

#[test]
fn specializations_and_matching_agree_with_direct_finite_definitions() {
    let graphs = [
        unit_graph(4, &[(0, 1), (1, 0), (2, 1), (3, 2), (0, 3), (0, 2)]),
        unit_graph(4, &[(0, 0), (0, 1), (1, 0), (3, 2), (2, 3)]),
        unit_graph(4, &[(0, 3), (0, 3), (3, 3), (1, 0), (2, 1)]),
        unit_graph(6, &[(0, 1), (2, 3), (4, 5)]),
    ];
    let limits = TcsLimits::default();
    let p = BigRational::new(1.into(), 3.into());
    for graph in &graphs {
        let tutte = tutte_polynomial(graph, limits).unwrap();
        for (x, y) in [(0_i64, 2_i64), (3, 4), (-2, 1)] {
            let values =
                HashMap::from([(Symbol::new("x"), x.into()), (Symbol::new("y"), y.into())]);
            assert_eq!(tutte.evaluate(&values).unwrap(), subset_tutte(graph, x, y));
        }
        let chromatic = chromatic_polynomial(graph, limits).unwrap();
        let flow = flow_polynomial(graph, limits).unwrap();
        for colors in [2, 3] {
            assert_eq!(
                chromatic.evaluate(&q(colors as i64)),
                BigRational::from_integer(colorings(graph, colors).into())
            );
            assert_eq!(
                flow.evaluate(&q(colors as i64)),
                BigRational::from_integer(flows(graph, colors).into())
            );
        }
        let reliability = all_terminal_reliability_polynomial(graph, limits).unwrap();
        assert_eq!(reliability.evaluate(&p), direct_reliability(graph, &p));
        assert_eq!(
            matching_polynomial(graph, limits).unwrap(),
            subset_matching(graph)
        );
    }
}

#[test]
fn limits_abort_without_returning_partial_polynomials() {
    let graph = unit_graph(3, &[(0, 1), (1, 2), (2, 0)]);
    for limits in [
        TcsLimits {
            max_states: 1,
            ..TcsLimits::default()
        },
        TcsLimits {
            max_work: 0,
            ..TcsLimits::default()
        },
    ] {
        assert!(matches!(
            tutte_polynomial(&graph, limits),
            Err(TcsError::LimitExceeded(_))
        ));
        for compute in [
            chromatic_polynomial,
            flow_polynomial,
            all_terminal_reliability_polynomial,
            matching_polynomial,
        ] {
            assert!(matches!(
                compute(&graph, limits),
                Err(TcsError::LimitExceeded(_))
            ));
        }
    }
    let huge = unit_graph(usize::MAX, &[]);
    let limits = TcsLimits {
        max_work: usize::MAX,
        ..TcsLimits::default()
    };
    assert!(matches!(
        chromatic_polynomial(&huge, limits),
        Err(TcsError::LimitExceeded(_))
    ));
    assert!(matches!(
        matching_polynomial(&huge, limits),
        Err(TcsError::LimitExceeded(_))
    ));
}

#[test]
fn repeated_components_share_minor_states() {
    let graph = unit_graph(4, &[(0, 1), (1, 0), (2, 3), (3, 2)]);
    let limits = TcsLimits {
        max_states: 5,
        ..TcsLimits::default()
    };
    let tutte = tutte_polynomial(&graph, limits).unwrap();
    assert_eq!(
        terms(&tutte),
        vec![([0, 2], q(1)), ([1, 1], q(2)), ([2, 0], q(1))]
    );
}

fn unit_graph(order: usize, edges: &[(usize, usize)]) -> WeightedGraph {
    WeightedGraph::new(order, edges.iter().map(|&(u, v)| (u, v, q(1))).collect()).unwrap()
}

fn q(value: i64) -> BigRational {
    BigRational::from_integer(value.into())
}

fn poly(coefficients: &[i64]) -> UniPolynomial {
    UniPolynomial::from_coefficients(coefficients.iter().copied().map(q))
}

fn terms(poly: &Polynomial) -> Vec<([u32; 2], BigRational)> {
    poly.terms()
        .map(|(degree, c)| (degree.try_into().unwrap(), c.clone()))
        .collect()
}

fn subset_tutte(graph: &WeightedGraph, x: i64, y: i64) -> BigRational {
    let m = graph.edges().len();
    let all_components = subset_components(graph, (1 << m) - 1);
    (0_usize..1 << m)
        .map(|subset| {
            let components = subset_components(graph, subset);
            let rank_gap = (components - all_components) as i32;
            let nullity = (subset.count_ones() as usize + components - graph.order()) as i32;
            q(x - 1).pow(rank_gap) * q(y - 1).pow(nullity)
        })
        .sum()
}

fn direct_reliability(graph: &WeightedGraph, p: &BigRational) -> BigRational {
    let m = graph.edges().len() as u32;
    (0_usize..1 << m)
        .filter(|&subset| subset_components(graph, subset) <= 1)
        .map(|subset| {
            let present = subset.count_ones();
            p.pow(present as i32) * (q(1) - p).pow((m - present) as i32)
        })
        .sum()
}

fn subset_components(graph: &WeightedGraph, subset: usize) -> usize {
    let mut labels: Vec<_> = (0..graph.order()).collect();
    for (i, &(u, v, _)) in graph.edges().iter().enumerate() {
        if subset & (1 << i) != 0 {
            let (from, to) = (labels[u], labels[v]);
            for label in &mut labels {
                if *label == from {
                    *label = to;
                }
            }
        }
    }
    labels.sort_unstable();
    labels.dedup();
    labels.len()
}

fn colorings(graph: &WeightedGraph, q: usize) -> usize {
    (0..q.pow(graph.order() as u32))
        .filter(|&assignment| {
            let color = |v| (assignment / q.pow(v as u32)) % q;
            graph.edges().iter().all(|&(u, v, _)| color(u) != color(v))
        })
        .count()
}

fn flows(graph: &WeightedGraph, q: usize) -> usize {
    (0..(q - 1).pow(graph.edges().len() as u32))
        .filter(|&assignment| {
            let mut balances = vec![0; graph.order()];
            let mut assignment = assignment;
            for &(u, v, _) in graph.edges() {
                let nonzero = assignment % (q - 1) + 1;
                assignment /= q - 1;
                balances[u] += nonzero;
                balances[v] += q - nonzero;
            }
            balances.iter().all(|b| b.is_multiple_of(q))
        })
        .count()
}

fn subset_matching(graph: &WeightedGraph) -> UniPolynomial {
    let n = graph.order();
    let mut coefficients = vec![q(0); n + 1];
    for subset in 0_usize..1 << graph.edges().len() {
        let mut degrees = vec![0; n];
        for (i, &(u, v, _)) in graph.edges().iter().enumerate() {
            if subset & (1 << i) != 0 {
                degrees[u] += 1;
                degrees[v] += 1;
            }
        }
        if degrees.iter().all(|&d| d <= 1) {
            let k = subset.count_ones() as usize;
            coefficients[n - 2 * k] += q(if k.is_multiple_of(2) { 1 } else { -1 });
        }
    }
    UniPolynomial::from_coefficients(coefficients)
}
