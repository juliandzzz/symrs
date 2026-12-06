use symrs_algebra::{SparseRationalFunctionMatrix, solve_sparse_rational_modular};

#[path = "fixtures/sparse_modular.rs"]
mod fixtures;

#[test]
fn modular_sparse_solve_matches_direct_on_a_small_ibp_style_system() {
    let (matrix, rhs, expected) = fixtures::ibp_system(5);
    let direct_rhs = SparseRationalFunctionMatrix::from_triplets(
        rhs.len(),
        1,
        rhs.iter().enumerate().map(|(i, b)| (i, 0, b.clone())),
    )
    .unwrap();
    let modular = solve_sparse_rational_modular(&matrix, &rhs).unwrap();
    let direct = matrix.solve(&direct_rhs).unwrap();
    assert_eq!(modular, expected);
    for (i, entry) in modular.iter().enumerate() {
        assert_eq!(direct.get(i, 0), Some(entry));
    }
}
