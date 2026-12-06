use symrs::{Expr, Polynomial, Symbol};
use symrs_algebra::ideal::ideals::PolynomialIdeal;

pub(crate) fn p(expr: Expr) -> Polynomial {
    Polynomial::from_expr(&expr).unwrap()
}
pub(crate) fn v(name: &str) -> Expr {
    Expr::symbol(name)
}
pub(crate) fn n(number: i64) -> Expr {
    Expr::integer(number)
}
pub(crate) fn pow(expr: Expr, exponent: u32) -> Expr {
    Expr::pow(expr, exponent).unwrap()
}
pub(crate) fn sub(left: Expr, right: Expr) -> Expr {
    Expr::add([left, Expr::mul([n(-1), right])])
}
pub(crate) fn names<const N: usize>(names: [&str; N]) -> [Symbol; N] {
    names.map(Symbol::new)
}
pub(crate) fn ideal(
    variables: &[Symbol],
    equations: impl IntoIterator<Item = Polynomial>,
) -> PolynomialIdeal {
    PolynomialIdeal::new(equations, variables.iter().cloned()).unwrap()
}
