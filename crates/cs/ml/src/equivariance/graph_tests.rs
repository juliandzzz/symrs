use super::*;

#[test]
fn weighted_polynomial_uses_ascending_coefficients_and_is_local() {
    let graph = WeightedGraph::from_edges(5, &weighted_path()).unwrap();
    let filter = [q(1, 1), q(-1, 2), q(1, 4), q(0, 1)];
    let signal = [q(1, 1), q(3, 1), q(-2, 1), q(4, 1), q(0, 1)];
    let expected = [q(0, 1), q(25, 2), q(-14, 1), q(9, 1), q(-3, 2)];
    assert_eq!(graph.apply_filter(&filter, &signal).unwrap(), expected);

    let mut changed = signal;
    changed[3] = q(-9, 1);
    changed[4] = q(101, 2);
    let changed = graph.apply_filter(&filter, &changed).unwrap();
    assert_eq!(changed[0], expected[0]);
    assert_ne!(changed[1], expected[1]);
}

#[test]
fn filter_and_kernel_projection_commute_with_vertex_relabeling() {
    let order = [4, 2, 0, 5, 1, 3];
    let edges = weighted_path();
    let relabeled_edges = edges
        .clone()
        .map(|(u, v, weight)| (order[u], order[v], weight));
    let graph = WeightedGraph::from_edges(order.len(), &edges).unwrap();
    let relabeled = WeightedGraph::from_edges(order.len(), &relabeled_edges).unwrap();
    let filter = [q(-2, 3), q(3, 2), q(1, 5), q(-4, 7)];
    let signal = [q(3, 2), q(-7, 1), q(1, 1), q(5, 3), q(2, 1), q(11, 1)];
    let permute = |values: &[BigRational]| {
        let mut permuted = vec![BigRational::zero(); order.len()];
        for (old, &new) in order.iter().enumerate() {
            permuted[new] = values[old].clone();
        }
        permuted
    };
    let permuted_signal = permute(&signal);
    let original = graph.apply_filter(&filter, &signal).unwrap();
    assert_eq!(
        relabeled.apply_filter(&filter, &permuted_signal).unwrap(),
        permute(&original)
    );
    let projection = graph.project_onto_kernel(&signal).unwrap();
    assert_eq!(
        relabeled.project_onto_kernel(&permuted_signal).unwrap(),
        permute(&projection)
    );
}

#[test]
fn constant_polynomials_scale_and_zero_polynomials_annihilate() {
    let graph = WeightedGraph::from_edges(2, &[(0, 1, q(5, 3))]).unwrap();
    let signal = [q(2, 3), q(-4, 3)];
    assert_eq!(
        graph.apply_filter(&[q(3, 2), q(0, 1)], &signal).unwrap(),
        [q(1, 1), q(-2, 1)]
    );
    assert_eq!(
        graph.apply_filter(&[], &signal).unwrap(),
        [q(0, 1), q(0, 1)]
    );
    assert_eq!(
        graph.apply_filter(&[q(0, 1), q(0, 1)], &signal).unwrap(),
        [q(0, 1), q(0, 1)]
    );
}

#[test]
fn disconnected_oversmoothing_preserves_component_means_with_exact_decay() {
    let graph =
        WeightedGraph::from_edges(5, &[(0, 1, q(3, 2)), (2, 3, q(1, 2)), (1, 2, q(0, 1))]).unwrap();
    let filter = [q(1, 1), q(-1, 2)];
    let certificate = graph.certify_oversmoothing(&filter, q(1, 2)).unwrap();
    let signal = [q(1, 1), q(5, 1), q(0, 1), q(2, 1), q(8, 1)];
    let projection = graph.project_onto_kernel(&signal).unwrap();
    assert_eq!(projection, [q(3, 1), q(3, 1), q(1, 1), q(1, 1), q(8, 1)]);
    assert_eq!(
        graph.apply_filter(&filter, &projection).unwrap(),
        projection
    );
    assert_eq!(certificate.contraction_radius(), &q(1, 2));
    assert_eq!(certificate.apply_repeated(&signal, 0).unwrap(), signal);
    assert_eq!(
        certificate.apply_repeated(&signal, 1).unwrap(),
        [q(4, 1), q(2, 1), q(1, 2), q(3, 2), q(8, 1)]
    );

    for (steps, bound) in [q(10, 1), q(5, 2), q(5, 8), q(5, 32)]
        .into_iter()
        .enumerate()
    {
        let iterated = certificate.apply_repeated(&signal, steps).unwrap();
        let squared_distance = iterated
            .iter()
            .zip(&projection)
            .map(|(value, mean)| (value - mean).pow(2))
            .sum::<BigRational>();
        assert_eq!(squared_distance, bound);
        assert_eq!(
            certificate.squared_error_bound(&signal, steps).unwrap(),
            bound
        );
    }
}

#[test]
fn exact_psd_certificate_accepts_and_rejects_rational_bounds_on_irrational_modes() {
    // The positive Laplacian eigenvalues are 3 ± √3, so max |p(λ)| = (1 + √3)/4.
    let graph = WeightedGraph::from_edges(3, &[(0, 1, q(1, 1)), (1, 2, q(2, 1))]).unwrap();
    let filter = [q(1, 1), q(-1, 4)];
    assert!(graph.certify_oversmoothing(&filter, q(7, 10)).is_ok());
    for rho in [q(2, 3), q(5, 8)] {
        // At rho = 5/8 the first upper slack has zero diagonal but nonzero off-diagonal.
        assert_eq!(
            graph.certify_oversmoothing(&filter, rho).unwrap_err(),
            GraphError::NotContractive
        );
    }
}

#[test]
fn certificate_rejects_a_negative_mode_below_minus_rho() {
    let graph = WeightedGraph::from_edges(2, &[(0, 1, q(3, 2))]).unwrap();
    let filter = [q(1, 1), q(-1, 2)];
    assert_eq!(
        graph.certify_oversmoothing(&filter, q(1, 4)).unwrap_err(),
        GraphError::NotContractive
    );
    assert!(graph.certify_oversmoothing(&filter, q(1, 2)).is_ok());
}

#[test]
fn zero_radius_certificate_gives_the_projection_in_one_step() {
    let graph = WeightedGraph::from_edges(2, &[(0, 1, q(1, 1))]).unwrap();
    let filter = [q(1, 1), q(0, 1), q(-1, 4)];
    let certificate = graph.certify_oversmoothing(&filter, q(0, 1)).unwrap();
    let signal = [q(1, 1), q(-1, 1)];
    assert_eq!(
        certificate.squared_error_bound(&signal, 0).unwrap(),
        q(2, 1)
    );
    assert_eq!(
        certificate.squared_error_bound(&signal, 1).unwrap(),
        q(0, 1)
    );
    assert_eq!(
        certificate.apply_repeated(&signal, 1).unwrap(),
        [q(0, 1), q(0, 1)]
    );
}

#[test]
fn graphs_without_adjacency_have_no_modes_to_contract() {
    let empty = WeightedGraph::from_edges(0, &[]).unwrap();
    let edgeless = WeightedGraph::from_edges(2, &[(0, 1, q(0, 1))]).unwrap();
    let filter = [q(1, 1), q(7, 2)];
    let x = [q(3, 1), q(-1, 1)];
    assert_eq!(empty.vertex_count(), 0);
    assert_eq!(edgeless.vertex_count(), 2);
    for (graph, signal) in [(&empty, &x[..0]), (&edgeless, &x[..])] {
        let certificate = graph.certify_oversmoothing(&filter, q(0, 1)).unwrap();
        assert_eq!(graph.project_onto_kernel(signal).unwrap(), signal);
        assert_eq!(certificate.apply_repeated(signal, 3).unwrap(), signal);
        assert_eq!(certificate.squared_error_bound(signal, 3).unwrap(), q(0, 1));
    }
}

#[test]
fn invalid_edge_data_and_unrepresentable_order_are_rejected() {
    assert_eq!(
        WeightedGraph::from_edges(2, &[(0, 2, q(1, 1))]).unwrap_err(),
        GraphError::EdgeEndpoint {
            edge: 0,
            vertex: 2,
            vertices: 2
        },
    );
    assert_eq!(
        WeightedGraph::from_edges(2, &[(1, 1, q(0, 1))]).unwrap_err(),
        GraphError::SelfLoop { edge: 0, vertex: 1 },
    );
    for weight in [q(-1, 3), raw_q(1, 0)] {
        assert_eq!(
            WeightedGraph::from_edges(2, &[(0, 1, weight)]).unwrap_err(),
            GraphError::EdgeWeight { edge: 0 }
        );
    }
    assert_eq!(
        WeightedGraph::from_edges(usize::MAX, &[]).unwrap_err(),
        GraphError::VertexCount {
            vertices: usize::MAX
        },
    );
}

#[test]
fn invalid_signal_dimensions_and_zero_denominators_are_rejected() {
    let graph = WeightedGraph::from_edges(2, &[(0, 1, q(1, 1))]).unwrap();
    let filter = [q(1, 1), q(-1, 2)];
    let certificate = graph.certify_oversmoothing(&filter, q(0, 1)).unwrap();
    let x = [q(9, 1), q(7, 1)];
    let length_error = GraphError::SignalLength {
        expected: 2,
        actual: 1,
    };
    assert_eq!(graph.apply_filter(&[], &x[..1]).unwrap_err(), length_error);
    assert_eq!(
        graph.project_onto_kernel(&x[..1]).unwrap_err(),
        length_error
    );
    assert_eq!(
        certificate.apply_repeated(&x[..1], 0).unwrap_err(),
        length_error
    );
    assert_eq!(
        certificate.squared_error_bound(&x[..1], 0).unwrap_err(),
        length_error
    );
    assert_eq!(
        graph
            .apply_filter(&[], &[q(1, 1), raw_q(0, 0)])
            .unwrap_err(),
        GraphError::SignalEntry { vertex: 1 }
    );
    let invalid = [q(1, 1), raw_q(0, 0)];
    assert_eq!(
        graph.apply_filter(&invalid, &x).unwrap_err(),
        GraphError::Coefficient { degree: 1 }
    );
    assert_eq!(
        graph.certify_oversmoothing(&invalid, q(0, 1)).unwrap_err(),
        GraphError::Coefficient { degree: 1 }
    );
}

#[test]
fn certificate_requires_unit_constant_and_a_strict_radius() {
    let graph = WeightedGraph::from_edges(2, &[(0, 1, q(1, 1))]).unwrap();
    for filter in [&[][..], &[q(0, 1), q(-1, 3)], &[q(-1, 1)]] {
        assert_eq!(
            graph.certify_oversmoothing(filter, q(1, 2)).unwrap_err(),
            GraphError::NonUnitConstant
        );
    }
    let filter = [q(1, 1), q(-1, 2)];
    for rho in [q(-1, 2), q(1, 1), q(2, 1), raw_q(0, 0)] {
        assert_eq!(
            graph.certify_oversmoothing(&filter, rho).unwrap_err(),
            GraphError::ContractionRadius
        );
    }
    assert_eq!(
        graph
            .certify_oversmoothing(&[q(1, 1)], q(3, 4))
            .unwrap_err(),
        GraphError::NotContractive
    );
}

#[test]
fn noncanonical_rationals_are_interpreted_by_value() {
    let graph = WeightedGraph::from_edges(2, &[(0, 1, raw_q(-2, -2))]).unwrap();
    let filter = [raw_q(-3, -3), raw_q(2, -4)];
    let certificate = graph.certify_oversmoothing(&filter, raw_q(-1, -2)).unwrap();
    let signal = [raw_q(-2, -2), raw_q(6, 2)];
    assert_eq!(certificate.contraction_radius(), &q(1, 2));
    assert_eq!(
        certificate.apply_repeated(&signal, 1).unwrap(),
        [q(2, 1), q(2, 1)]
    );
}

fn weighted_path() -> [(usize, usize, BigRational); 6] {
    [
        (0, 1, q(1, 6)),
        (1, 0, q(1, 3)),
        (1, 2, q(2, 1)),
        (2, 3, q(1, 1)),
        (3, 4, q(1, 1)),
        (0, 4, q(0, 1)),
    ]
}

fn q(n: i64, d: i64) -> BigRational {
    BigRational::new(n.into(), d.into())
}

fn raw_q(n: i64, d: i64) -> BigRational {
    BigRational::new_raw(n.into(), d.into())
}
