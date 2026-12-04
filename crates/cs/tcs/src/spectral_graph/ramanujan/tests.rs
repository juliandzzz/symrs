use super::*;

#[test]
fn inertia_accepts_zero_diagonal_pivots_and_zero_eigenvalues() {
    // The span of e₀ and e₂ has eigenvalues ±2; the remaining direction is null.
    let matrix = [[0, 0, -2], [0, 0, 0], [-2, 0, 0]]
        .into_iter()
        .map(|row| {
            row.into_iter()
                .map(|n| BigRational::from_integer(n.into()))
                .collect()
        })
        .collect();
    assert_eq!(positive_inertia(matrix), 1);
}
