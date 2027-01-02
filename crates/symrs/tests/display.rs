use symrs::{Expr, SymbolicExprMatrix};

#[test]
fn matrix_display_preserves_row_boundaries_and_zeros() {
    let matrix = SymbolicExprMatrix::from_rows(vec![
        vec![Expr::symbol("x"), Expr::integer(0)],
        vec![Expr::integer(0), Expr::integer(2)],
    ])
    .unwrap();
    assert_eq!(matrix.to_string(), "[[x, 0], [0, 2]]");
}
