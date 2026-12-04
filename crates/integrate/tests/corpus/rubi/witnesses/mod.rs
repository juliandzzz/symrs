mod algebraic_1;
mod algebraic_2;
mod algebraic_3;
mod circular_1;
mod circular_2;
mod circular_3;
mod circular_4;
mod circular_5;
mod exponential;
mod hyperbolic;
mod inverse;
mod logarithmic;

use symrs_core::Expr;

type Witness = (&'static str, fn(&Expr) -> Option<Expr>);

pub(super) fn cases() -> Vec<(String, Expr)> {
    let x = Expr::symbol("x");
    let groups = [
        algebraic_1::CASES,
        algebraic_2::CASES,
        algebraic_3::CASES,
        exponential::CASES,
        logarithmic::CASES,
        circular_1::CASES,
        circular_2::CASES,
        circular_3::CASES,
        circular_4::CASES,
        circular_5::CASES,
        inverse::CASES,
        hyperbolic::CASES,
    ];
    groups
        .into_iter()
        .flatten()
        .map(|(id, build)| {
            (
                format!("rubi-witness-{id}"),
                build(&x).unwrap_or_else(|| panic!("invalid fixture for {id}")),
            )
        })
        .collect()
}

fn rational(numerator: i64, denominator: i64) -> Expr {
    Expr::rational(numerator, denominator).expect("nonzero fixture denominator")
}

fn ratio(numerator: Expr, denominator: Expr) -> Option<Expr> {
    Some(Expr::mul([numerator, Expr::pow(denominator, -1).ok()?]))
}

fn raise(base: Expr, exponent: Expr) -> Option<Expr> {
    Expr::pow_rational(base, exponent.as_rational()?.clone()).ok()
}

fn unary(head: &str, argument: Expr) -> Expr {
    Expr::apply(head, [argument])
}
