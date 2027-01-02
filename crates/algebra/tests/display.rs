use symrs_algebra::Polynomial;
use symrs_core::Expr;

#[test]
fn polynomial_display_matches_its_expression() {
    let expr = Expr::symbol("x") + 2;
    let poly = Polynomial::try_from(&expr).unwrap();
    assert_eq!(poly.to_string(), expr.to_string());
}
