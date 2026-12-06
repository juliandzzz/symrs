use super::*;

#[test]
fn rational_derivative_matches_independent_quotient_rule_and_keeps_guards() {
    let x = Expr::symbol("x");
    let y = Expr::symbol("y");
    let variable = Symbol::new("x");
    let numerator = Expr::add([
        power(x.clone(), 3),
        Expr::mul([Expr::integer(2), x.clone()]),
        y.clone(),
    ]);
    let denominator = Expr::add([power(x.clone(), 2), power(y, 2), Expr::integer(1)]);
    let source = Expr::mul([numerator, power(denominator, -1)]);

    let derivative = differentiate(&source, &variable).expect("rational derivative");
    let actual_value =
        RationalFunction::from_expr_algebraic(&derivative).expect("derivative is rational");
    let expected_value = quotient_rule_oracle(&source, &variable);

    assert_eq!(actual_value, expected_value);
    assert_eq!(derivative.domain_conditions(), source.domain_conditions());
}
