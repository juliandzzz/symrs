use std::collections::{HashSet, VecDeque};

use num_bigint::BigUint;
use num_traits::Zero;

use super::*;

#[test]
fn validates_skew_symmetrizability_globally() {
    let nonsquare = vec![vec![0, 1]];
    assert_eq!(
        ExchangeMatrix::new(nonsquare),
        Err(ClusterError::NonSquareMatrix)
    );
    for invalid in [
        vec![vec![1]],
        vec![vec![0, 1], vec![0, 0]],
        vec![vec![0, 1], vec![2, 0]],
        vec![vec![0, 2, -1], vec![-1, 0, 2], vec![2, -1, 0]],
    ] {
        assert_eq!(
            ExchangeMatrix::new(invalid),
            Err(ClusterError::NotSkewSymmetrizable)
        );
    }
    let rows = vec![
        vec![0, 2, -6, 0],
        vec![-1, 0, 3, 0],
        vec![1, -1, 0, 0],
        vec![0; 4],
    ];
    let exchange = ExchangeMatrix::new(rows).unwrap();
    for k in 0..exchange.rank() {
        let mutated = exchange.mutate(k).unwrap();
        assert!(ExchangeMatrix::new(mutated.rows().to_vec()).is_ok());
        assert_eq!(mutated.mutate(k).unwrap(), exchange);
    }
    assert_eq!(
        ExchangeMatrix::type_a(65),
        Err(ClusterError::RankLimitExceeded { rank: 65 })
    );
    assert_eq!(
        exchange.mutate(4),
        Err(ClusterError::InvalidDirection {
            direction: 4,
            rank: 4
        })
    );
}

#[test]
fn exact_laurent_mutation_divides_by_nonmonomial_and_is_involutive() {
    let limits = ClusterLimits::default();
    let initial = ClusterSeed::new(ExchangeMatrix::type_a(2).unwrap());
    let first = initial.mutate(0, limits).unwrap();
    let second = first.mutate(1, limits).unwrap();
    assert_eq!(
        small_terms(&first.variables()[0]),
        vec![(vec![-1, 0], 1), (vec![-1, 1], 1)]
    );
    assert_eq!(
        small_terms(&second.variables()[1]),
        vec![(vec![-1, -1], 1), (vec![-1, 0], 1), (vec![0, -1], 1)],
    );
    assert_eq!(second.mutate(1, limits).unwrap(), first);
    assert_eq!(first.mutate(0, limits).unwrap(), initial);
    assert!(second.g_vector(1).is_none());
    assert!(second.c_vector(1).is_none());
    assert!(second.f_polynomial(1).is_none());
}

#[test]
fn laurent_coefficients_are_not_machine_width() {
    let limits = ClusterLimits::default();
    let exchange = ExchangeMatrix::new(vec![vec![0, 100], vec![-1, 0]]).unwrap();
    let seed = ClusterSeed::new(exchange)
        .mutate(0, limits)
        .unwrap()
        .mutate(1, limits)
        .unwrap();
    let expected = BigUint::parse_bytes(b"100891344545564193334812497256", 10).unwrap();
    assert_eq!(
        seed.variables()[1]
            .terms()
            .find(|(powers, _)| *powers == [-100, 49])
            .unwrap()
            .1,
        &expected
    );
}

#[test]
fn principal_coefficients_match_exact_a2_data() {
    let limits = ClusterLimits::default();
    let initial = ClusterSeed::principal(ExchangeMatrix::type_a(2).unwrap());
    assert_eq!(initial.g_vector(0), Some([1, 0].as_slice()));
    assert_eq!(initial.c_vector(1), Some(vec![0, 1]));
    assert_eq!(
        small_terms(&initial.f_polynomial(0).unwrap()),
        vec![(vec![0, 0], 1)]
    );
    assert!(initial.g_vector(2).is_none());
    assert!(initial.c_vector(2).is_none());
    assert!(initial.f_polynomial(2).is_none());

    let first = initial.mutate(0, limits).unwrap();
    assert_eq!(first.c_vector(0), Some(vec![-1, 0]));
    assert_eq!(first.c_vector(1), Some(vec![1, 1]));
    assert_eq!(first.g_vector(0), Some([-1, 1].as_slice()));
    assert_eq!(
        small_terms(&first.f_polynomial(0).unwrap()),
        vec![(vec![0, 0], 1), (vec![1, 0], 1)]
    );

    let second = first.mutate(1, limits).unwrap();
    assert_eq!(second.c_vector(0), Some(vec![0, 1]));
    assert_eq!(second.c_vector(1), Some(vec![-1, -1]));
    assert_eq!(second.g_vector(1), Some([-1, 0].as_slice()));
    assert_eq!(
        small_terms(&second.f_polynomial(1).unwrap()),
        vec![(vec![0, 0], 1), (vec![1, 0], 1), (vec![1, 1], 1)],
    );
    assert_eq!(second.mutate(1, limits).unwrap(), first);
    assert_eq!(first.mutate(0, limits).unwrap(), initial);
}

#[test]
fn finite_graphs_have_expected_counts_and_preserve_every_mutation() {
    let limits = ClusterLimits::default();
    let a = [1, 2, 5, 14, 42]
        .into_iter()
        .enumerate()
        .map(|(rank, count)| (ExchangeMatrix::type_a(rank).unwrap(), count));
    let other = [
        (
            ExchangeMatrix::new(vec![vec![0, 1], vec![-2, 0]]).unwrap(),
            6,
        ),
        (
            ExchangeMatrix::new(vec![vec![0, 1], vec![-3, 0]]).unwrap(),
            8,
        ),
        (
            ExchangeMatrix::new(vec![
                vec![0, 1, 1, 1],
                vec![-1, 0, 0, 0],
                vec![-1, 0, 0, 0],
                vec![-1, 0, 0, 0],
            ])
            .unwrap(),
            50,
        ),
    ];
    for (exchange, count) in a.chain(other) {
        for initial in [
            ClusterSeed::new(exchange.clone()),
            ClusterSeed::principal(exchange.clone()),
        ] {
            let graph = ExchangeGraph::enumerate(initial, limits.with_max_vertices(count)).unwrap();
            let seeds: Vec<_> = graph.seeds().collect();
            assert_eq!(seeds.len(), count);
            assert_eq!(seeds.iter().copied().collect::<HashSet<_>>().len(), count);
            let mut permuted_edge = false;
            for (vertex, source) in seeds.iter().enumerate() {
                let edges = graph.mutations(vertex).unwrap();
                assert_eq!(edges.len(), exchange.rank());
                assert_eq!(
                    edges
                        .iter()
                        .map(|edge| edge.target())
                        .collect::<HashSet<_>>()
                        .len(),
                    edges.len()
                );
                for (direction, edge) in edges.iter().enumerate() {
                    let reverse = edge.reverse_direction();
                    let adjacent = seeds[edge.target()];
                    assert_ne!(edge.target(), vertex);
                    assert_eq!(
                        graph.mutations(edge.target()).unwrap()[reverse].target(),
                        vertex
                    );
                    assert_eq!(
                        graph.mutations(edge.target()).unwrap()[reverse].reverse_direction(),
                        direction
                    );
                    let mutated = source.mutate(direction, limits).unwrap();
                    assert_eq!(
                        adjacent.variables()[reverse],
                        mutated.variables()[direction]
                    );
                    assert_eq!(&mutated.canonicalized().0, adjacent);
                    assert!(
                        adjacent.variables()[reverse]
                            .terms()
                            .all(|(_, c)| !c.is_zero())
                    );
                    if let Some(f) = adjacent.f_polynomial(reverse) {
                        assert!(f.terms().all(|(powers, _)| powers.iter().all(|&p| p >= 0)));
                        assert!(adjacent.g_vector(reverse).is_some());
                    }
                    permuted_edge |= direction != reverse;
                }
            }
            if exchange.rank() >= 2 {
                assert!(
                    permuted_edge,
                    "expected mutation direction to change under canonicalization"
                );
            }
        }
    }
}

#[test]
fn associahedron_flips_model_type_a_mutation_graphs() {
    let limits = ClusterLimits::default();
    for (rank, count) in [1, 2, 5, 14, 42].into_iter().enumerate() {
        let polygon = Associahedron::type_a(rank, limits.with_max_vertices(count)).unwrap();
        assert_eq!(polygon.polygon_vertices(), rank + 3);
        let triangles: Vec<_> = polygon.triangulations().collect();
        assert_eq!(triangles.len(), count);
        assert_eq!(
            triangles
                .iter()
                .flat_map(|t| t.diagonals())
                .collect::<HashSet<_>>()
                .len(),
            rank * (rank + 3) / 2
        );
        let graph = ExchangeGraph::enumerate(
            ClusterSeed::new(ExchangeMatrix::type_a(rank).unwrap()),
            limits,
        )
        .unwrap();
        let seeds: Vec<_> = graph.seeds().collect();
        let mut correspondence = vec![None; count];
        correspondence[0] = Some((0, (0..rank).collect::<Vec<_>>()));
        let mut queue = VecDeque::from([0]);
        while let Some(vertex) = queue.pop_front() {
            let (triangulation, slots) = correspondence[vertex].as_ref().unwrap().clone();
            let diagonals = triangles[triangulation].diagonals();
            assert_eq!(diagonals.len(), rank);
            let flips = polygon.flips(triangulation).unwrap();
            assert_eq!(flips.len(), rank);
            for (direction, edge) in graph.mutations(vertex).unwrap().iter().enumerate() {
                let flip = flips[slots[direction]];
                let reverse = polygon.flips(flip.target()).unwrap()[flip.reverse_direction()];
                assert_eq!(reverse.target(), triangulation);
                assert_eq!(reverse.reverse_direction(), slots[direction]);
                let target_diagonals = triangles[flip.target()].diagonals();
                let next_slots = seeds[edge.target()]
                    .variables()
                    .iter()
                    .enumerate()
                    .map(|(k, var)| {
                        if k == edge.reverse_direction() {
                            flip.reverse_direction()
                        } else {
                            let old = seeds[vertex]
                                .variables()
                                .iter()
                                .position(|v| v == var)
                                .unwrap();
                            target_diagonals
                                .binary_search(&diagonals[slots[old]])
                                .unwrap()
                        }
                    })
                    .collect();
                let next = (flip.target(), next_slots);
                if let Some(old) = &correspondence[edge.target()] {
                    assert_eq!(*old, next);
                } else {
                    correspondence[edge.target()] = Some(next);
                    queue.push_back(edge.target());
                }
            }
        }
        assert_eq!(
            correspondence
                .into_iter()
                .map(|entry| entry.unwrap().0)
                .collect::<HashSet<_>>()
                .len(),
            count
        );
    }
}

#[test]
fn default_graph_budget_handles_the_4862_triangulations_of_an_undecagon() {
    let graph = Associahedron::type_a(8, ClusterLimits::default()).unwrap();
    assert_eq!(graph.triangulations().len(), 4_862);
}

#[test]
fn limits_fail_explicitly_without_a_partial_graph_or_seed() {
    let limits = ClusterLimits::default();
    let seed = ClusterSeed::new(ExchangeMatrix::type_a(2).unwrap());
    assert_eq!(
        seed.mutate(0, limits.with_max_terms(1)),
        Err(ClusterError::TermLimitExceeded { limit: 1 })
    );
    assert_eq!(
        seed.mutate(0, limits.with_max_work(0)),
        Err(ClusterError::WorkLimitExceeded { limit: 0 })
    );
    let isolated = ClusterSeed::new(ExchangeMatrix::type_a(1).unwrap());
    assert_eq!(
        isolated.mutate(0, limits.with_max_coefficient_bits(1)),
        Err(ClusterError::CoefficientLimitExceeded { limit: 1 })
    );
    let overflow = ExchangeMatrix::new(vec![vec![0, i32::MIN], vec![1, 0]]).unwrap();
    assert_eq!(overflow.mutate(0), Err(ClusterError::IntegerOverflow));
    let affine = ClusterSeed::new(ExchangeMatrix::new(vec![vec![0, 2], vec![-2, 0]]).unwrap());
    assert_eq!(
        ExchangeGraph::enumerate(affine, limits.with_max_vertices(8)).unwrap_err(),
        ClusterError::VertexLimitExceeded { limit: 8 }
    );
    assert_eq!(
        Associahedron::type_a(2, limits.with_max_vertices(4)).unwrap_err(),
        ClusterError::VertexLimitExceeded { limit: 4 }
    );
    assert_eq!(
        Associahedron::type_a(0, limits.with_max_vertices(0)).unwrap_err(),
        ClusterError::VertexLimitExceeded { limit: 0 }
    );
}

fn small_terms(poly: &LaurentPolynomial) -> Vec<(Vec<i32>, u32)> {
    poly.terms()
        .map(|(powers, coefficient)| (powers.to_vec(), u32::try_from(coefficient).unwrap()))
        .collect()
}
