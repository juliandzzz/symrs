use super::convergence::HyperlogLimits;
use super::fubini::{LinearReducibilityError, symbolic_cut_invariant};
use super::integrate::{
    GraphPeriodOptions, IntegrationError, integrate_graph_period, integrate_graph_period_with,
    integrate_projective_graph_period,
};
use crate::graph::{FeynmanGraph, InternalEdge};
use num_bigint::BigInt;
use symrs_core::Expr;

fn graph(vertices: usize, edges: impl IntoIterator<Item = (usize, usize)>) -> FeynmanGraph {
    let mut graph = FeynmanGraph::new();
    let ids = (0..vertices)
        .map(|_| graph.add_vertex())
        .collect::<Vec<_>>();
    for (u, v) in edges {
        graph
            .add_internal_edge(InternalEdge::new(ids[u], ids[v], Expr::integer(0)))
            .unwrap();
    }
    graph
}

fn wheel(n: usize) -> FeynmanGraph {
    graph(
        n + 1,
        (1..=n)
            .map(|i| (i, i % n + 1))
            .chain((1..=n).map(|i| (0, i))),
    )
}

fn zigzag(n: usize) -> FeynmanGraph {
    graph(
        n + 1,
        (0..=n).flat_map(|i| {
            (0..i).filter_map(move |j| ((i - j).min(n + 2 - i + j) <= 2).then_some((i, j)))
        }),
    )
}

#[test]
fn residue_certificates_cover_wheels_and_zigzags_up_to_sixteen_parameters() {
    let limits = HyperlogLimits::default();
    let exponents = [-2, 0].map(BigInt::from);
    for n in [3, 4, 5, 8] {
        for family in [wheel(n), zigzag(n)] {
            let symanzik = family.symanzik(symbolic_cut_invariant).unwrap();
            let certify = |settings| {
                symanzik
                    .graph_period_convergence(&exponents, settings)
                    .unwrap()
            };
            assert!(certify(limits).is_some());
            assert!(certify(limits.with_max_convergence_parameters(2 * n - 1)).is_none());
            assert!(certify(limits.with_max_convergence_states((1 << (2 * n)) - 1)).is_none());
        }
    }
}

#[test]
fn residue_rejects_subdivergent_bubbles_and_wrong_projective_weight() {
    let bubbles = graph(3, [(0, 1), (0, 1), (1, 2), (1, 2)]);
    let symanzik = bubbles.symanzik(symbolic_cut_invariant).unwrap();
    let limits = HyperlogLimits::default();
    assert!(
        symanzik
            .graph_period_convergence(&[-2, 0].map(BigInt::from), limits)
            .unwrap()
            .is_none()
    );
    let wheel = wheel(4).symanzik(symbolic_cut_invariant).unwrap();
    assert!(
        wheel
            .graph_period_convergence(&[-1, 0].map(BigInt::from), limits)
            .unwrap()
            .is_none()
    );
}

#[test]
fn family_periods_are_exact_and_include_the_odd_zigzag_correction() {
    for (graph, numerator, denominator, weight) in [
        (wheel(4), 20, 1, 5),
        (wheel(5), 70, 1, 7),
        (zigzag(5), 441, 8, 7),
        (zigzag(6), 168, 1, 9),
    ] {
        let started = std::time::Instant::now();
        let result = integrate_graph_period(&graph).unwrap();
        eprintln!("{result}: {:?}", started.elapsed());
        assert_eq!(
            result,
            Expr::mul([
                Expr::rational(numerator, denominator).unwrap(),
                Expr::apply("Zeta", [Expr::integer(weight)])
            ])
        );
    }
}

#[test]
fn wheel_normalization_matches_direct_hyperlog_integration() {
    let graph = wheel(3);
    let polynomials = graph.symanzik(symbolic_cut_invariant).unwrap();
    let direct = integrate_projective_graph_period(&graph, &polynomials).unwrap();
    assert_eq!(integrate_graph_period(&graph).unwrap(), direct);
}

#[test]
fn residue_parameter_override_works_beyond_default() {
    // A one-loop cycle has U = sum(x_i), so Ω/U^17 is integrable.
    let cycle = graph(17, (0..17).map(|i| (i, (i + 1) % 17)));
    let symanzik = cycle.symanzik(symbolic_cut_invariant).unwrap();
    let limits = HyperlogLimits::default();
    let exponents = [-17, 0].map(BigInt::from);
    assert!(
        symanzik
            .graph_period_convergence(&exponents, limits)
            .unwrap()
            .is_none()
    );
    assert!(
        symanzik
            .graph_period_convergence(&exponents, limits.with_max_convergence_parameters(17))
            .unwrap()
            .is_some()
    );
    const UNBOUNDED: HyperlogLimits = HyperlogLimits::unbounded();
    assert!(
        symanzik
            .graph_period_convergence(&exponents, UNBOUNDED)
            .unwrap()
            .is_some()
    );
    let too_few = UNBOUNDED.with_max_convergence_states((1 << 17) - 1);
    assert!(
        symanzik
            .graph_period_convergence(&exponents, too_few)
            .unwrap()
            .is_none()
    );
}

#[test]
fn cancellation_is_distinct_from_an_inconclusive_convergence_proof() {
    let graph = wheel(3);
    let symanzik = graph.symanzik(symbolic_cut_invariant).unwrap();
    let proof = symrs_core::with_timeout(std::time::Duration::ZERO, || {
        symanzik.graph_period_convergence(&[-2, 0].map(BigInt::from), HyperlogLimits::unbounded())
    });
    assert!(matches!(proof, Err(reason) if reason.is_timeout()));
    let token = symrs_core::CancellationToken::new();
    token.cancel();
    let result = symrs_core::with_cancellation(&token, || integrate_graph_period(&graph));
    assert!(matches!(result, Err(IntegrationError::Cancelled(reason)) if reason.is_requested()));
}

#[test]
fn closed_residues_require_the_correct_dimension_and_proof_budget() {
    let graph = wheel(4);
    // Forbid order search so declining the theorem is observable without a lengthy reduction.
    let mut options = GraphPeriodOptions::default();
    options.linear_reducibility.max_search_states = 0;
    options.limits = options.limits.with_max_convergence_parameters(6);
    assert!(matches!(
        integrate_graph_period_with(&graph, &options),
        Err(IntegrationError::LinearReducibility(
            LinearReducibilityError::SearchBudgetExhausted { limit: 0 }
        ))
    ));
    options.limits = options.limits.with_max_convergence_parameters(8);
    assert!(integrate_graph_period_with(&graph, &options).is_ok());
    options.dimension = 6;
    assert!(matches!(
        integrate_graph_period_with(&graph, &options),
        Err(IntegrationError::UnsupportedGraphDimension)
    ));
}
