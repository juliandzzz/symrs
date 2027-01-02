use std::collections::BTreeMap;
use std::convert::Infallible;

use num_rational::BigRational;
use symrs::math::hopf::HopfError;
use symrs_core::{Expr, Symbol};

use super::*;
use crate::graph::{ExternalLeg, FeynmanGraph, InternalEdge};

#[test]
fn primitive_bubble_and_phi3_triangle() {
    let bubble = phi4(2, &[(0, 1), (0, 1)], &[0, 0, 1, 1]);
    assert_eq!(bubble.superficial_degree(), 0);
    let x = GraphForest::from_iter([bubble.clone()]);
    let delta = GraphHopf
        .coproduct(&HopfElement::basis(x.clone()), HopfLimits::default())
        .unwrap();
    assert_eq!(
        delta,
        TensorElement::from_iter([
            ((x.clone(), GraphHopf.unit()), BigRational::one()),
            ((GraphHopf.unit(), x), BigRational::one())
        ])
    );
    let triangle = graph(3, &[(0, 1), (0, 2), (1, 2)], &[0, 1, 2]);
    assert_eq!(ScalarPowerCounting::PHI3.superficial_degree(&triangle), 0);
    assert_eq!(ScalarPowerCounting::PHI4.superficial_degree(&triangle), -2);
    assert!(GraphGenerator::new(graph(2, &[(0, 1)], &[]), ScalarPowerCounting::PHI4).is_err());
    assert!(
        GraphGenerator::new(graph(2, &[(0, 0), (1, 1)], &[]), ScalarPowerCounting::PHI4).is_err()
    );
    let tadpole = phi4(1, &[(0, 0)], &[0, 0]);
    assert_eq!(tadpole.superficial_degree(), 2);
    assert!(
        tadpole
            .proper_contractions(HopfLimits::default())
            .unwrap()
            .is_empty()
    );
}

#[test]
fn overlapping_sunset_embeddings_have_exact_multiplicity() {
    let sunset = phi4(2, &[(0, 1), (0, 1), (0, 1)], &[0, 1]);
    let limits = HopfLimits::default();
    assert_eq!(sunset.superficial_degree(), 2);
    let contractions = sunset.proper_contractions(limits).unwrap();
    assert_eq!(contractions.len(), 3);
    let (selected, bubble) = &contractions[0].components()[0];
    assert_eq!(selected.len(), 2);
    assert_eq!(bubble.graph().external_leg_count(), 4);
    assert_eq!(bubble.loop_number(), 1);
    assert_eq!(bubble.superficial_degree(), 0);
    let quotient = contractions[0].quotient();
    assert!(quotient.graph().has_tadpole());
    assert_eq!(
        quotient
            .counterterm_vertices()
            .map(|(_, d)| d)
            .collect::<Vec<_>>(),
        [0]
    );
    let reduced = GraphHopf
        .reduced_coproduct_basis(
            &GraphForest::from_iter([sunset.clone()]),
            &mut HopfBudget::new(limits),
        )
        .unwrap();
    assert_eq!(reduced.len(), 1);
    assert_eq!(
        reduced.coefficient(&(
            GraphForest::from_iter([bubble.clone()]),
            GraphForest::from_iter([quotient.clone()])
        )),
        BigRational::from_integer(3.into())
    );
    let forests = sunset.zimmermann_forests(limits).unwrap();
    assert_eq!(forests.len(), 4);
    assert!(forests.iter().all(|forest| forest.len() <= 1));
}

#[test]
fn disjoint_and_nested_factors_obey_hopf_axioms() {
    let chain = phi4(
        4,
        &[(0, 1), (0, 1), (1, 2), (1, 2), (2, 3), (2, 3)],
        &[0, 0, 3, 3],
    );
    let limits = HopfLimits::default();
    let contractions = chain.proper_contractions(limits).unwrap();
    assert_eq!(contractions.len(), 6);
    let simultaneous = contractions
        .iter()
        .find(|c| c.components().len() == 2)
        .unwrap();
    assert_eq!(simultaneous.quotient().loop_number(), 1);
    assert_eq!(simultaneous.quotient().superficial_degree(), 0);
    let forests = chain.zimmermann_forests(limits).unwrap();
    assert_eq!(forests.len(), 11);
    assert_eq!(forests.iter().filter(|forest| forest.len() == 2).count(), 5);
    assert!(
        forests
            .iter()
            .filter(|forest| forest.len() == 2)
            .any(|forest| {
                let [a, b] = forest.as_slice() else {
                    unreachable!()
                };
                a.iter().all(|id| b.contains(id)) || b.iter().all(|id| a.contains(id))
            })
    );
    let x = GraphForest::from_iter([chain]);
    let a = GraphForest::from_iter([simultaneous.components()[0].1.clone()]);
    assert!(GraphHopf.verify_coassociativity(&x, limits).unwrap());
    assert!(GraphHopf.verify_antipode_axiom(&x, limits).unwrap());
    assert!(
        GraphHopf
            .verify_bialgebra_homomorphism(&x, &a, limits)
            .unwrap()
    );
    let doubled = GraphForest::from_iter([a.components()[0].clone(), a.components()[0].clone()]);
    let delta = GraphHopf
        .coproduct(&HopfElement::basis(doubled), limits)
        .unwrap();
    assert_eq!(
        delta.coefficient(&(a.clone(), a)),
        BigRational::from_integer(2.into())
    );
}

#[test]
fn quadratic_insertions_keep_power_counting_through_nested_contraction() {
    // A one-loop self-energy tadpole inserted into a 4-point bubble. Naively
    // deleting the subgraph without decorating its residue would give ω = −2.
    let inserted = phi4(3, &[(0, 1), (0, 2), (1, 2), (2, 2)], &[0, 0, 1, 1]);
    let limits = HopfLimits::default();
    let contractions = inserted.proper_contractions(limits).unwrap();
    assert_eq!(contractions.len(), 1);
    let quotient = contractions[0].quotient();
    assert_eq!(
        quotient
            .counterterm_vertices()
            .map(|(_, d)| d)
            .collect::<Vec<_>>(),
        [2]
    );
    assert_eq!(quotient.superficial_degree(), 0);
    // An extra pair at vertex 1 makes the original inserted bubble a proper
    // divergence again. This exercises the 2→0 degree change of a nested residue.
    let outer = phi4(
        4,
        &[(0, 1), (0, 2), (1, 2), (2, 2), (1, 3), (1, 3)],
        &[0, 0, 3, 3],
    );
    assert!(
        GraphHopf
            .verify_coassociativity(&GraphForest::from_iter([outer]), limits)
            .unwrap()
    );
}

#[test]
fn canonical_contractions_ignore_routing_labels_but_preserve_cut_leg_types() {
    let build = |permuted| {
        let mut graph = FeynmanGraph::new();
        let mut vertices: Vec<_> = (0..2).map(|_| graph.add_vertex()).collect();
        if permuted {
            vertices.reverse();
        }
        let [a, b] = vertices.as_slice() else {
            unreachable!()
        };
        let cut = InternalEdge::new(*a, *b, Expr::integer(4))
            .with_particle("q")
            .directed();
        let line = InternalEdge::new(*a, *b, Expr::integer(0));
        let edges = if permuted {
            [line.clone(), cut, line]
        } else {
            [cut, line.clone(), line]
        };
        for edge in edges {
            graph.add_internal_edge(edge).unwrap();
        }
        graph
            .attach_external_leg(ExternalLeg::new(*a, "__ck_cut0", Expr::integer(0)))
            .unwrap();
        graph
            .attach_external_leg(ExternalLeg::new(*b, "p", Expr::integer(0)))
            .unwrap();
        GraphGenerator::new(graph, ScalarPowerCounting::PHI4).unwrap()
    };
    let a = build(false);
    let b = build(true);
    assert_eq!(a, b);
    let limits = HopfLimits::default();
    assert_eq!(
        GraphHopf
            .coproduct(
                &HopfElement::basis(GraphForest::from_iter([a.clone()])),
                limits
            )
            .unwrap(),
        GraphHopf
            .coproduct(&HopfElement::basis(GraphForest::from_iter([b])), limits)
            .unwrap()
    );
    let contractions = a.proper_contractions(limits).unwrap();
    let cut = contractions
        .iter()
        .map(|item| &item.components()[0].1)
        .find(|component| {
            component
                .graph()
                .external_legs()
                .any(|leg| leg.particle() == Some("q"))
        })
        .unwrap();
    let typed_legs: Vec<_> = cut
        .graph()
        .external_legs()
        .filter(|leg| leg.particle() == Some("q"))
        .collect();
    assert_eq!(typed_legs.len(), 2);
    assert_eq!(typed_legs.iter().filter(|leg| leg.is_outgoing()).count(), 1);
    assert!(
        typed_legs
            .iter()
            .all(|leg| *leg.mass_squared() == Expr::integer(4))
    );
}

#[test]
fn budget_fails_before_large_subset_enumeration() {
    let graph = phi4(2, &[(0, 1); 70], &[0, 1]);
    let limits = HopfLimits::default().with_max_degree(70).with_max_steps(10);
    assert!(matches!(
        graph.proper_contractions(limits),
        Err(HopfError::LimitExceeded("steps"))
    ));
}

#[test]
fn coassociativity_on_small_multigraphs() {
    let endpoints = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)];
    let limits = HopfLimits::default();
    let mut checked = 0;
    for mut pattern in 0..3usize.pow(endpoints.len() as u32) {
        let mut edges = Vec::new();
        for ends in endpoints {
            edges.extend(std::iter::repeat_n(ends, pattern % 3));
            pattern /= 3;
        }
        if edges.len() > 5 {
            continue;
        }
        for counting in [ScalarPowerCounting::PHI4, ScalarPowerCounting::PHI3] {
            if let Ok(graph) = GraphGenerator::new(graph(3, &edges, &[0, 1, 2]), counting) {
                assert!(
                    GraphHopf
                        .verify_coassociativity(&GraphForest::from_iter([graph]), limits)
                        .unwrap(),
                    "edge multiset {edges:?} under {counting:?}"
                );
                checked += 1;
            }
        }
    }
    assert_eq!(checked, 74);
}

#[test]
fn ms_preserves_guarded_zeros_and_reports_power_overflow() {
    let x = Expr::symbol("x");
    let guarded = x.div(&x).unwrap() - 1;
    let poles = series([(-1, guarded.clone()), (1, int(2))]).pole_part();
    assert_eq!(poles.terms().collect::<Vec<_>>(), [(-1, &guarded)]);
    let target = MinimalSubtraction::<Infallible>::new();
    assert!(matches!(
        target.multiply(&series([(i32::MIN, int(1))]), &series([(-1, int(1))])),
        Err(MsError::ExponentOverflow)
    ));
}

#[test]
fn ms_massless_bubble_and_sunset_have_local_poles() {
    let [p2, l, zeta2] = symbols();
    let bubble = phi4(2, &[(0, 1), (0, 1)], &[0, 0, 1, 1]);
    let limits = HopfLimits::default();
    let amplitude = massless_bubble(&l, &zeta2);
    let result =
        minimal_subtraction(bubble, |_| Ok::<_, Infallible>(amplitude.clone()), limits).unwrap();
    assert_eq!(result.counterterm, series([(-1, int(-1))]));
    assert_eq!(
        result.renormalized.coefficient(0),
        Expr::add([int(2), -l.clone()])
    );
    result
        .counterterm
        .certify_local_poles(&BTreeMap::new(), 0)
        .unwrap();

    let sunset = phi4(2, &[(0, 1), (0, 1), (0, 1)], &[0, 1]);
    let result = minimal_subtraction(
        sunset,
        |g| {
            // Regardless of the contracted vertex, the remaining massless tadpole
            // is scaleless in dimensional regularization.
            Ok::<_, Infallible>(if g.loop_number() == 2 {
                // G(1,1)G(1,ε) = Γ(2ε−1)Γ(1−ε)^3 / Γ(3−3ε).
                series([
                    (-1, rational(-1, 4) * p2.clone()),
                    (
                        0,
                        p2.clone() * (rational(-13, 8) + rational(1, 2) * l.clone()),
                    ),
                ])
            } else if g.graph().has_tadpole() {
                MsLaurentSeries::default()
            } else {
                assert_eq!(g.graph().internal_edge_count(), 2);
                amplitude.clone()
            })
        },
        limits,
    )
    .unwrap();
    assert_eq!(result.counterterm, series([(-1, rational(1, 4) * p2)]));
    result
        .counterterm
        .certify_local_poles(&BTreeMap::from([(Symbol::new("p2"), 2)]), 2)
        .unwrap();
    assert_eq!(result.renormalized.pole_part(), MsLaurentSeries::default());
    assert_eq!(
        result.renormalized.coefficient(0),
        symrs_core::expand(&(Expr::symbol("p2") * (rational(-13, 8) + rational(1, 2) * l)))
            .unwrap()
    );
}

#[test]
fn ms_nested_bubble_cancels_nonlocal_poles_and_uses_positive_orders() {
    let [_, l, zeta2] = symbols();
    let graph = phi4(3, &[(0, 1), (0, 1), (0, 2), (1, 2)], &[0, 1, 2, 2]);
    let limits = HopfLimits::default();
    assert_eq!(graph.proper_contractions(limits).unwrap().len(), 1);
    let one_loop = massless_bubble(&l, &zeta2);
    // At vanishing momentum on vertex 0 and spacelike transfer p at 1, loop
    // integration gives G(1,1)G(1+ε,1) (p²)^(-2ε), with the MS-bar measure.
    let two_loop = series([
        (-2, rational(1, 2)),
        (-1, rational(5, 2) - l.clone()),
        (
            0,
            rational(19, 2) - rational(1, 2) * zeta2 - int(5) * l.clone() + l.clone() * l.clone(),
        ),
    ]);
    assert!(matches!(
        two_loop.certify_local_poles(&BTreeMap::new(), 0),
        Err(LocalityError::NotPolynomial { power: -1, .. })
    ));
    let result = minimal_subtraction(
        graph,
        |g| {
            Ok::<_, Infallible>(if g.loop_number() == 2 {
                two_loop.clone()
            } else {
                one_loop.clone()
            })
        },
        limits,
    )
    .unwrap();
    assert_eq!(
        result.counterterm,
        series([(-2, rational(1, 2)), (-1, rational(-1, 2))])
    );
    result
        .counterterm
        .certify_local_poles(&BTreeMap::new(), 0)
        .unwrap();
    assert_eq!(result.renormalized.pole_part(), MsLaurentSeries::default());
    assert_eq!(
        result.renormalized.coefficient(0),
        rational(11, 2) - int(3) * l.clone() + rational(1, 2) * l.clone() * l
    );
}

#[test]
fn ms_double_fish_subtracts_both_vertex_overlapping_bubbles() {
    let [_, l, zeta2] = symbols();
    let fish = phi4(3, &[(0, 1), (0, 1), (1, 2), (1, 2)], &[0, 0, 2, 2]);
    let limits = HopfLimits::default();
    assert_eq!(fish.proper_contractions(limits).unwrap().len(), 2);
    assert_eq!(fish.zimmermann_forests(limits).unwrap().len(), 3);
    let b = massless_bubble(&l, &zeta2);
    let b_squared = MinimalSubtraction::<Infallible>::new()
        .multiply(&b, &b)
        .unwrap();
    let result = minimal_subtraction(
        fish,
        |g| {
            Ok::<_, Infallible>(if g.loop_number() == 2 {
                b_squared.clone()
            } else {
                b.clone()
            })
        },
        limits,
    )
    .unwrap();
    assert_eq!(result.counterterm, series([(-2, int(1))]));
    result
        .counterterm
        .certify_local_poles(&BTreeMap::new(), 0)
        .unwrap();
    assert_eq!(result.renormalized.pole_part(), MsLaurentSeries::default());
    assert_eq!(
        result.renormalized.coefficient(0),
        int(4) - int(4) * l.clone() + l.clone() * l
    );
}

#[test]
fn locality_rejects_bad_rules_and_excess_dimension() {
    let [p2, l, _] = symbols();
    let bubble = phi4(2, &[(0, 1), (0, 1)], &[0, 0, 1, 1]);
    let result = minimal_subtraction(
        bubble,
        |_| Ok::<_, Infallible>(series([(-1, l.clone())])),
        HopfLimits::default(),
    )
    .unwrap();
    assert!(matches!(
        result.counterterm.certify_local_poles(&BTreeMap::new(), 0),
        Err(LocalityError::NotPolynomial { power: -1, .. })
    ));
    let quadratic = series([(-1, p2)]);
    assert!(matches!(
        quadratic.certify_local_poles(&BTreeMap::new(), 2),
        Err(LocalityError::UnlistedSymbol { power: -1, .. })
    ));
    assert!(matches!(
        quadratic.certify_local_poles(&BTreeMap::from([(Symbol::new("p2"), 2)]), 0),
        Err(LocalityError::Degree { power: -1, .. })
    ));
}

fn phi4(vertices: usize, edges: &[(usize, usize)], external: &[usize]) -> GraphGenerator {
    GraphGenerator::new(graph(vertices, edges, external), ScalarPowerCounting::PHI4).unwrap()
}

fn graph(vertices: usize, edges: &[(usize, usize)], external: &[usize]) -> FeynmanGraph {
    let mut graph = FeynmanGraph::new();
    let vertices: Vec<_> = (0..vertices).map(|_| graph.add_vertex()).collect();
    for &(u, v) in edges {
        graph
            .add_internal_edge(InternalEdge::new(vertices[u], vertices[v], int(0)))
            .unwrap();
    }
    for (i, &v) in external.iter().enumerate() {
        graph
            .attach_external_leg(ExternalLeg::new(vertices[v], format!("p{i}"), int(0)))
            .unwrap();
    }
    graph
}

fn int(value: i32) -> Expr {
    Expr::integer(value)
}
fn rational(numerator: i32, denominator: i32) -> Expr {
    Expr::rational(numerator, denominator).unwrap()
}
fn series(terms: impl IntoIterator<Item = (i32, Expr)>) -> MsLaurentSeries {
    MsLaurentSeries::from_terms(terms).unwrap()
}

fn symbols() -> [Expr; 3] {
    let p2 = Expr::symbol("p2");
    let log_ratio = Expr::apply("ln", [Expr::symbol("p2_over_mu2")]);
    let zeta2 = Expr::symbol("zeta2");
    [p2, log_ratio, zeta2]
}

fn massless_bubble(l: &Expr, zeta2: &Expr) -> MsLaurentSeries {
    // In the Euclidean MS-bar measure G(a,b) has gamma factors
    // Γ(a+b−d/2)Γ(d/2−a)Γ(d/2−b) / [Γ(a)Γ(b)Γ(d−a−b)].
    // For a=b=1 this is (1−2ε)^(-1)/ε times the gamma ratio whose
    // MS-bar-normalized log starts at −ζ(2) ε²/2.
    series([
        (-1, int(1)),
        (0, int(2) - l.clone()),
        (
            1,
            int(4) - rational(1, 2) * zeta2.clone() - int(2) * l.clone()
                + rational(1, 2) * l.clone() * l.clone(),
        ),
    ])
}
