use super::*;

#[test]
fn elimination_handles_cycles_cliques_isolates_and_the_empty_graph() {
    let limits = TcsLimits::default();
    for (n, edges, width) in [
        (6, &[(0, 1), (1, 2), (2, 3), (3, 0)][..], 2),
        (4, &[(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)][..], 3),
        (5, &[(0, 1), (1, 2), (1, 3)][..], 1),
        (0, &[][..], 0),
    ] {
        let graph = UndirectedGraph::new(n, edges, limits).unwrap();
        let decomposition = exact_treewidth(&graph, limits).unwrap();
        assert_eq!(decomposition.width(), width);
        decomposition.verify(&graph, limits).unwrap();
    }
}

#[test]
fn verifies_provided_order_and_rejects_bad_certificates() {
    let limits = TcsLimits::default();
    let graph = UndirectedGraph::new(4, &[(0, 1), (0, 2), (0, 3)], limits).unwrap();
    let decomposition = tree_decomposition_from_order(&graph, &[0, 1, 2, 3], limits).unwrap();
    assert_eq!(decomposition.width(), 3);
    decomposition.verify(&graph, limits).unwrap();
    for bad in [&[0, 1, 1, 3][..], &[0, 1, 2, 4], &[0, 1, 2]] {
        assert!(matches!(
            tree_decomposition_from_order(&graph, bad, limits),
            Err(TcsError::InvalidInput(_))
        ));
    }
    for (bags, edges) in [
        (
            vec![vec![0, 1], vec![1, 2], vec![0, 3]],
            vec![(0, 1), (1, 2)],
        ),
        (vec![vec![0, 1], vec![2], vec![0, 3]], vec![(0, 1), (0, 2)]),
        (vec![vec![0, 1, 2, 3], vec![], vec![]], vec![(0, 1), (0, 1)]),
        (vec![vec![0, 0, 1, 2, 3]], vec![]),
    ] {
        assert!(matches!(
            TreeDecomposition::new(&graph, bags, edges, limits),
            Err(TcsError::InvalidCertificate(_))
        ));
    }
}

#[test]
fn exact_search_improves_a_suboptimal_greedy_order() {
    let limits = TcsLimits::default();
    let edges = [
        (0, 1),
        (0, 2),
        (0, 5),
        (1, 3),
        (1, 4),
        (2, 3),
        (2, 4),
        (3, 4),
        (3, 5),
        (4, 5),
    ];
    let graph = UndirectedGraph::new(6, &edges, limits).unwrap();
    // Minimum degree is three, but the greedy first choice (vertex zero) fills a K5.
    let greedy = tree_decomposition_from_order(&graph, &[0, 1, 2, 3, 4, 5], limits).unwrap();
    assert_eq!(greedy.width(), 4);
    let exact = exact_treewidth(&graph, limits).unwrap();
    assert_eq!(exact.width(), 3);
    exact.verify(&graph, limits).unwrap();
}

#[test]
fn exhausted_search_cannot_return_the_greedy_bound() {
    let limits = TcsLimits::default();
    let graph = UndirectedGraph::new(6, &[(0, 1), (1, 2), (2, 0)], limits).unwrap();
    for limits in [
        limits.with_max_states(6),
        limits.with_max_work(1),
        limits.with_max_matrix_entries(35),
    ] {
        assert!(matches!(
            exact_treewidth(&graph, limits),
            Err(TcsError::LimitExceeded(_))
        ));
    }
}
