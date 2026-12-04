use super::*;

#[test]
fn validates_csr_and_transposes_rectangular_patterns() {
    let pattern = SparsityPattern::from_csr(4, 3, vec![0, 2, 2, 3, 4], vec![0, 2, 1, 0]).unwrap();
    let transpose = pattern.transpose();
    assert_eq!(transpose.row_offsets(), &[0, 2, 3, 4]);
    assert_eq!(transpose.column_indices(), &[0, 3, 2, 0]);
    assert_eq!(transpose.transpose(), pattern);
    assert_eq!(pattern.rows(), 4);
    assert_eq!(pattern.cols(), 3);
    assert!(matches!(
        SparsityPattern::from_csr(1, 1, vec![1, 1], vec![0]),
        Err(SparsityError::InvalidOffsets)
    ));
    assert!(matches!(
        SparsityPattern::from_csr(3, 1, vec![0, 2, 1, 2], vec![0, 0]),
        Err(SparsityError::InvalidOffsets)
    ));
    assert!(matches!(
        SparsityPattern::from_csr(1, 1, vec![0, 1], vec![1]),
        Err(SparsityError::ColumnOutOfBounds { row: 0, column: 1 })
    ));
    assert!(matches!(
        SparsityPattern::from_csr(1, 1, vec![0, 2], vec![0, 0]),
        Err(SparsityError::UnsortedColumns { row: 0 })
    ));
    assert!(matches!(
        SparsityPattern::from_csr(1, 2, vec![0, 2], vec![1, 0]),
        Err(SparsityError::UnsortedColumns { row: 0 })
    ));
    assert!(matches!(
        SparsityPattern::from_csr(0, MAX_DIMENSION + 1, vec![0], vec![]),
        Err(SparsityError::Dimension { .. })
    ));
    assert!(matches!(
        star_color_hessian(&pattern),
        Err(StarColoringError::NotSymmetric)
    ));
}

#[test]
fn row_and_column_colors_are_deterministic_and_independent() {
    let pattern = SparsityPattern::from_sorted_rows(5, [[0, 1], [1, 2], [2, 3], [3, 4], [0, 4]]);
    let columns = pattern.color_columns().unwrap();
    let rows = color_rows(&pattern).unwrap();
    assert_eq!(columns.colors(), &[0, 1, 0, 1, 2]);
    assert_eq!(rows.colors(), columns.colors());
    assert_eq!(columns.color_count(), 3);
    assert_eq!(color_columns(&pattern).unwrap(), columns);
    assert_matching_colors(&pattern, &columns);
    assert_matching_colors(&pattern.transpose(), &rows);
}

#[test]
fn star_colors_certify_direct_recovery_on_every_five_vertex_graph() {
    let n = 5;
    let edges: Vec<_> = (0..n)
        .flat_map(|u| ((u + 1)..n).map(move |v| (u, v)))
        .collect();
    for mask in 0..(1 << edges.len()) {
        let mut rows = vec![vec![]; n];
        for (index, &(u, v)) in edges.iter().enumerate() {
            if (mask >> index) & 1 == 1 {
                rows[u].push(v);
                rows[v].push(u);
            }
        }
        let pattern = SparsityPattern::from_sorted_rows(n, rows);
        let coloring = pattern.star_color().unwrap();
        let colors = coloring.colors();
        for (u, v) in edges
            .iter()
            .copied()
            .filter(|(u, v)| pattern.row(*u).contains(v))
        {
            assert_ne!(colors[u], colors[v], "mask {mask}, edge ({u}, {v})");
            let u_count = pattern
                .row(u)
                .iter()
                .filter(|&&w| colors[w] == colors[v])
                .count();
            let v_count = pattern
                .row(v)
                .iter()
                .filter(|&&w| colors[w] == colors[u])
                .count();
            assert!(u_count == 1 || v_count == 1, "mask {mask}, edge ({u}, {v})");
        }
    }
}

#[test]
fn conflict_search_is_work_bounded() {
    let pattern = SparsityPattern::from_sorted_rows(3_000, std::iter::once(0..3_000));
    assert_eq!(color_columns(&pattern), Err(WorkLimit));
    assert_eq!(pattern.star_color(), Err(StarColoringError::NotSymmetric));
}

fn assert_matching_colors(pattern: &SparsityPattern, coloring: &Coloring) {
    for row in 0..pattern.rows() {
        let colors = pattern
            .row(row)
            .iter()
            .map(|&col| coloring.colors()[col])
            .collect::<std::collections::BTreeSet<_>>();
        assert_eq!(colors.len(), pattern.row(row).len());
    }
}
