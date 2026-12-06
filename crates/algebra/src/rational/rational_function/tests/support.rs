use std::collections::HashMap;

use super::*;

pub(super) fn polynomial(expression: &Expr) -> Polynomial {
    Polynomial::from_expr(expression).expect("supported polynomial expression")
}

pub(super) fn difference(left: Expr, right: Expr) -> Expr {
    Expr::add([left, Expr::mul([Expr::integer(-1), right])])
}

pub(super) fn eval_values(x: i64, y: i64) -> HashMap<Symbol, BigRational> {
    HashMap::from([
        (Symbol::new("x"), BigRational::from_integer(x.into())),
        (Symbol::new("y"), BigRational::from_integer(y.into())),
    ])
}
