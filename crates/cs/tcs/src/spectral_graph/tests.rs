use super::*;

#[test]
fn weighted_matrices_distinguish_loop_degree_from_laplacian() {
    let graph = WeightedGraph::new(
        3,
        vec![
            (0, 1, rational(1, 2)),
            (1, 0, rational(3, 2)),
            (1, 2, rational(3, 4)),
            (0, 2, integer(4)),
            (1, 1, rational(2, 3)),
        ],
    )
    .unwrap();
    let limits = TcsLimits::default();
    assert_eq!(
        graph.adjacency(limits).unwrap(),
        vec![
            integers([0, 2, 4]),
            vec![integer(2), rational(4, 3), rational(3, 4)],
            vec![integer(4), rational(3, 4), integer(0)],
        ]
    );
    assert_eq!(
        graph.degrees(limits).unwrap(),
        vec![integer(6), rational(49, 12), rational(19, 4)]
    );
    assert_eq!(
        graph.degree_matrix(limits).unwrap(),
        vec![
            integers([6, 0, 0]),
            vec![integer(0), rational(49, 12), integer(0)],
            vec![integer(0), integer(0), rational(19, 4)],
        ]
    );
    assert_eq!(
        graph.laplacian(limits).unwrap(),
        vec![
            integers([6, -2, -4]),
            vec![integer(-2), rational(11, 4), rational(-3, 4)],
            vec![integer(-4), rational(-3, 4), rational(19, 4)],
        ]
    );
    // Select any two different sides of the triangle; the parallel side has total weight 2.
    assert_eq!(graph.spanning_tree_weight(limits).unwrap(), rational(25, 2));
}

#[test]
fn matrix_tree_handles_signed_pivot_and_degenerate_graphs() {
    let limits = TcsLimits::default();
    let signed = WeightedGraph::new(
        3,
        vec![(0, 1, integer(1)), (0, 2, integer(-1)), (1, 2, integer(1))],
    )
    .unwrap();
    assert_eq!(signed.spanning_tree_weight(limits).unwrap(), integer(-1));
    assert!(matches!(
        signed.effective_resistance(0, 1, limits),
        Err(TcsError::Unsupported(_))
    ));
    assert_eq!(
        unit_graph(3, &[(0, 1)])
            .spanning_tree_weight(limits)
            .unwrap(),
        integer(0)
    );
    assert_eq!(
        unit_graph(1, &[(0, 0)])
            .spanning_tree_weight(limits)
            .unwrap(),
        integer(1)
    );
    assert_eq!(
        unit_graph(0, &[]).spanning_tree_weight(limits).unwrap(),
        integer(0)
    );
}

#[test]
fn conductance_preserves_component_volume_and_rejects_bad_witnesses() {
    let graph = WeightedGraph::new(
        5,
        vec![
            (0, 1, rational(1, 2)),
            (0, 1, rational(3, 2)),
            (1, 2, rational(1, 3)),
            (1, 1, rational(7, 3)),
            (3, 4, integer(50)),
            (2, 3, integer(0)),
        ],
    )
    .unwrap();
    let limits = TcsLimits::default();
    let certificate = graph.resistance_certificate(0, 2, limits).unwrap();
    // Resistance is 1/2 + 3 in series; the loop adds to volume, not resistance.
    assert_eq!(certificate.resistance, rational(7, 2));
    assert_eq!(
        certificate.potentials,
        vec![
            rational(7, 2),
            integer(3),
            integer(0),
            integer(0),
            integer(0)
        ]
    );
    assert_eq!(
        graph.effective_resistance(2, 0, limits).unwrap(),
        rational(7, 2)
    );
    assert_eq!(graph.commute_time(0, 2, limits).unwrap(), rational(98, 3));
    assert!(
        graph
            .verify_resistance_certificate(0, 2, &certificate, limits)
            .unwrap()
    );
    assert!(matches!(
        graph.commute_time(0, 3, limits),
        Err(TcsError::Unsupported(_))
    ));
    assert_eq!(graph.commute_time(3, 3, limits).unwrap(), integer(0));

    let mut shifted = certificate.clone();
    for potential in &mut shifted.potentials {
        *potential += integer(11);
    }
    assert!(
        graph
            .verify_resistance_certificate(0, 2, &shifted, limits)
            .unwrap()
    );
    shifted.potentials[1] += integer(1);
    assert!(
        !graph
            .verify_resistance_certificate(0, 2, &shifted, limits)
            .unwrap()
    );
    let bad_value = ResistanceCertificate {
        resistance: integer(2),
        ..certificate
    };
    assert!(
        !graph
            .verify_resistance_certificate(0, 2, &bad_value, limits)
            .unwrap()
    );
    let corrupt = ResistanceCertificate {
        resistance: BigRational::new_raw(0.into(), 0.into()),
        ..bad_value
    };
    assert!(
        !graph
            .verify_resistance_certificate(0, 2, &corrupt, limits)
            .unwrap()
    );
}

#[test]
fn hashimoto_arcs_and_bass_polynomial_handle_loops_and_parallel_edges() {
    let graph = unit_graph(2, &[(0, 0), (0, 1), (1, 0)]);
    let limits = TcsLimits::default();
    assert_eq!(
        graph.hashimoto_matrix(limits).unwrap(),
        vec![
            vec![1, 0, 1, 0, 0, 1],
            vec![0, 1, 1, 0, 0, 1],
            vec![0, 0, 0, 0, 1, 0],
            vec![1, 1, 0, 0, 0, 1],
            vec![1, 1, 1, 0, 0, 0],
            vec![0, 0, 0, 1, 0, 0],
        ]
    );
    // Expansion of det(I − uB) from this explicit six-arc matrix.
    assert_eq!(
        graph.ihara_zeta_inverse(limits).unwrap().coefficients(),
        integers([1, -2, -1, 0, 3, 2, -3])
    );
}

#[test]
fn bass_removes_negative_exponent_without_changing_cyclic_components() {
    let limits = TcsLimits::default();
    let triangle_with_isolate = unit_graph(4, &[(0, 1), (1, 2), (2, 0)]);
    // The arc matrix has two directed 3-cycles; the isolate adds no arcs.
    assert_eq!(
        triangle_with_isolate
            .ihara_zeta_inverse(limits)
            .unwrap()
            .coefficients(),
        integers([1, 0, 0, -2, 0, 0, 1])
    );
    let forest = unit_graph(4, &[(0, 1), (1, 2)]);
    assert_eq!(
        forest.ihara_zeta_inverse(limits).unwrap().coefficients(),
        integers([1])
    );
    assert_eq!(
        unit_graph(0, &[])
            .ihara_zeta_inverse(limits)
            .unwrap()
            .coefficients(),
        integers([1])
    );
}

#[test]
fn ramanujan_accepts_exact_bound_and_rejects_strict_failure() {
    let limits = TcsLimits::default();
    // Looping every vertex of C_n □ K₂ gives 5-regular adjacency eigenvalues
    // 2 + 2 cos(2πk/n) ± 1. The largest nontrivial one equals 4 at n = 6
    // and exceeds 4 at n = 7; all eigenvalues for n = 6 are at least −1.
    assert!(looped_prism(6).is_ramanujan(limits).unwrap());
    assert!(!looped_prism(7).is_ramanujan(limits).unwrap());
    let bipartite = unit_graph(
        6,
        &(0..3)
            .flat_map(|u| (3..6).map(move |v| (u, v)))
            .collect::<Vec<_>>(),
    );
    assert!(bipartite.is_ramanujan(limits).unwrap()); // K₃,₃: ±3 are both trivial.
    assert!(
        unit_graph(4, &[(0, 1), (1, 2), (2, 3), (3, 0)])
            .is_ramanujan(limits)
            .unwrap()
    );
    assert!(unit_graph(2, &[(0, 1)]).is_ramanujan(limits).unwrap());
    assert!(matches!(
        unit_graph(4, &[(0, 1), (2, 3)]).is_ramanujan(limits),
        Err(TcsError::Unsupported(_))
    ));
}

#[test]
fn ramanujan_polynomial_witness_is_checked_by_independent_determinants() {
    use symrs_algebra::UniPolynomial;

    let limits = TcsLimits::default();
    let k4 = unit_graph(4, &[(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]);
    let certificate = k4.ramanujan_certificate(limits).unwrap();
    // K₄ has spectrum 3, −1, −1, −1, so the deflated polynomial is (x+7)³.
    assert_eq!(
        certificate.nontrivial_characteristic.coefficients(),
        integers([343, 147, 21, 1])
    );
    assert!(certificate.is_ramanujan);
    assert!(
        k4.verify_ramanujan_certificate(&certificate, limits)
            .unwrap()
    );
    let wrong_spectrum = RamanujanCertificate {
        nontrivial_characteristic: UniPolynomial::from_coefficients(integers([344, 147, 21, 1])),
        is_ramanujan: true,
    };
    assert!(
        !k4.verify_ramanujan_certificate(&wrong_spectrum, limits)
            .unwrap()
    );
    let wrong_decision = RamanujanCertificate {
        is_ramanujan: false,
        ..certificate
    };
    assert!(
        !k4.verify_ramanujan_certificate(&wrong_decision, limits)
            .unwrap()
    );

    let endpoint = looped_prism(6).ramanujan_certificate(limits).unwrap();
    assert_eq!(
        endpoint.nontrivial_characteristic.coefficient(0),
        integer(0)
    );
    assert!(endpoint.is_ramanujan);

    let counterexample = looped_prism(7);
    let certificate = counterexample.ramanujan_certificate(limits).unwrap();
    assert!(!certificate.is_ramanujan);
    assert!(
        counterexample
            .verify_ramanujan_certificate(&certificate, limits)
            .unwrap()
    );
}

#[test]
fn public_boundaries_reject_invalid_domains_and_oversized_work() {
    let limits = TcsLimits::default();
    assert!(matches!(
        WeightedGraph::new(2, vec![(0, 2, integer(1))]),
        Err(TcsError::InvalidInput(_))
    ));
    assert!(matches!(
        WeightedGraph::new(1, vec![(0, 0, BigRational::new_raw(1.into(), 0.into()))]),
        Err(TcsError::InvalidInput(_))
    ));
    let weighted = WeightedGraph::new(
        2,
        vec![(0, 1, BigRational::new_raw((-2).into(), (-4).into()))],
    )
    .unwrap();
    assert_eq!(weighted.edges()[0].2, rational(1, 2));
    assert!(matches!(
        weighted.hashimoto_matrix(limits),
        Err(TcsError::Unsupported(_))
    ));
    assert!(matches!(
        weighted.ihara_zeta_inverse(limits),
        Err(TcsError::Unsupported(_))
    ));
    assert!(matches!(
        weighted.is_ramanujan(limits),
        Err(TcsError::Unsupported(_))
    ));
    let permissive = TcsLimits {
        max_states: usize::MAX,
        max_matrix_entries: usize::MAX,
        max_work: usize::MAX,
    };
    let huge = unit_graph(usize::MAX, &[(0, 0)]);
    assert!(matches!(
        huge.adjacency(permissive),
        Err(TcsError::LimitExceeded(_))
    ));
    assert!(matches!(
        huge.ihara_zeta_inverse(permissive),
        Err(TcsError::LimitExceeded(_))
    ));
    let zero_work = TcsLimits {
        max_work: 0,
        ..limits
    };
    assert!(matches!(
        weighted.laplacian(zero_work),
        Err(TcsError::LimitExceeded(_))
    ));
    assert!(matches!(
        looped_prism(6).is_ramanujan(zero_work),
        Err(TcsError::LimitExceeded(_))
    ));
}

fn looped_prism(ring_size: usize) -> WeightedGraph {
    let mut edges = Vec::new();
    for u in 0..ring_size {
        let v = (u + 1) % ring_size;
        edges.extend([
            (u, v),
            (u + ring_size, v + ring_size),
            (u, u + ring_size),
            (u, u),
            (u + ring_size, u + ring_size),
        ]);
    }
    unit_graph(ring_size * 2, &edges)
}

fn unit_graph(order: usize, edges: &[(usize, usize)]) -> WeightedGraph {
    WeightedGraph::new(
        order,
        edges.iter().map(|&(u, v)| (u, v, integer(1))).collect(),
    )
    .unwrap()
}

fn integers<const N: usize>(values: [i64; N]) -> Vec<BigRational> {
    values.into_iter().map(integer).collect()
}

fn integer(value: i64) -> BigRational {
    BigRational::from_integer(value.into())
}

fn rational(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(numerator.into(), denominator.into())
}
