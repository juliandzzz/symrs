//! Curated RUBI chapter 2/3/5 corpus cases.
//!
//! Every expression is built from exact rational constants and names `x` only.
//! Fixtures include sufficient real samples on the principal branch.

mod inverse;

use num_rational::BigRational;
use symrs_core::Expr;

pub(super) fn cases() -> Vec<(String, Expr)> {
    let x = Expr::symbol("x");
    let mut cases = Vec::new();
    exponential_powers(&x, &mut cases);
    exponential_binomial_powers(&x, &mut cases);
    exponential_polynomials(&x, &mut cases);
    logarithmic_polynomials(&x, &mut cases);
    logarithmic_binomials(&x, &mut cases);
    inverse::append_cases(&x, &mut cases);
    cases
}

fn exponential_powers(x: &Expr, cases: &mut Vec<(String, Expr)>) {
    let u = affine(x, integer(2), integer(3));
    let v = affine(x, integer(1), integer(-1));
    let w = affine(x, integer(0), rational(1, 2));
    let z = affine(x, integer(0), rational(-1, 3));
    let a = affine(x, integer(1), integer(2));
    let b = affine(x, integer(3), integer(-1));
    let c = affine(x, rational(2, 5), rational(1, 5));
    let d = affine(x, rational(1, 3), rational(-2, 3));
    push(
        cases,
        "rubi-2 exp power: exp(2+3x)^2",
        power(&call("exp", &u), 2),
    );
    push(
        cases,
        "rubi-2 exp power: exp(2+3x)^3",
        power(&call("exp", &u), 3),
    );
    push(
        cases,
        "rubi-2 exp power: exp(1-x)^4",
        power(&call("exp", &v), 4),
    );
    push(
        cases,
        "rubi-2 exp power: exp(2+3x)^-1",
        power(&call("exp", &u), -1),
    );
    push(
        cases,
        "rubi-2 exp power: exp(2+3x)^-2",
        power(&call("exp", &u), -2),
    );
    push(
        cases,
        "rubi-2 exp power: exp(x/2)^(1/2)",
        rational_power(&call("exp", &w), 1, 2),
    );
    push(
        cases,
        "rubi-2 exp power: exp(x/2)^(3/2)",
        rational_power(&call("exp", &w), 3, 2),
    );
    push(
        cases,
        "rubi-2 exp power: exp(-x/3)^(5/2)",
        rational_power(&call("exp", &z), 5, 2),
    );
    push(
        cases,
        "rubi-2 exp power: exp(1+2x)^(4/3)",
        rational_power(&call("exp", &a), 4, 3),
    );
    push(
        cases,
        "rubi-2 exp power: exp(3-x)^(-1/2)",
        rational_power(&call("exp", &b), -1, 2),
    );
    push(
        cases,
        "rubi-2 exp power: exp((2+x)/5)^(7/2)",
        rational_power(&call("exp", &c), 7, 2),
    );
    push(
        cases,
        "rubi-2 exp power: exp((1-2x)/3)^5",
        power(&call("exp", &d), 5),
    );
}

fn exponential_binomial_powers(x: &Expr, cases: &mut Vec<(String, Expr)>) {
    let one = call("exp", &x.clone());
    let shifted = call("exp", &affine(x, integer(1), integer(2)));
    let half = call("exp", &affine(x, integer(0), rational(1, 2)));
    let negative = call("exp", &affine(x, integer(0), integer(-1)));
    let linear = call("exp", &affine(x, integer(1), integer(-1)));
    let triple = call("exp", &affine(x, integer(0), integer(3)));
    let quarter = call("exp", &affine(x, integer(0), rational(1, 4)));
    let doubled = call("exp", &affine(x, integer(0), integer(2)));
    let minus_two = call("exp", &affine(x, integer(0), integer(-2)));
    push(
        cases,
        "rubi-2 exp binomial: (1+exp(x))^2",
        power(&sum([integer(1), one.clone()]), 2),
    );
    push(
        cases,
        "rubi-2 exp binomial: (1+exp(x))^3",
        power(&sum([integer(1), one.clone()]), 3),
    );
    push(
        cases,
        "rubi-2 exp binomial: (2+3exp(1+2x))^2",
        power(
            &sum([integer(2), product([integer(3), shifted.clone()])]),
            2,
        ),
    );
    push(
        cases,
        "rubi-2 exp binomial: (2+3exp(1+2x))^3",
        power(&sum([integer(2), product([integer(3), shifted])]), 3),
    );
    push(
        cases,
        "rubi-2 exp binomial: (1-exp(x/2))^4",
        power(&sum([integer(1), neg(half.clone())]), 4),
    );
    push(
        cases,
        "rubi-2 exp binomial: (3+exp(-x))^5",
        power(&sum([integer(3), negative]), 5),
    );
    push(
        cases,
        "rubi-2 exp binomial: (2+exp(1-x))^6",
        power(&sum([integer(2), linear]), 6),
    );
    push(
        cases,
        "rubi-2 exp binomial: (1/2+exp(3x))^3",
        power(&sum([rational(1, 2), triple]), 3),
    );
    push(
        cases,
        "rubi-2 exp binomial: (2-3exp(x/4))^2",
        power(&sum([integer(2), neg(product([integer(3), quarter]))]), 2),
    );
    push(
        cases,
        "rubi-2 exp binomial: (1+2exp(x))^7",
        power(&sum([integer(1), product([integer(2), one])]), 7),
    );
    push(
        cases,
        "rubi-2 exp binomial: (3+2exp(-2x))^4",
        power(&sum([integer(3), product([integer(2), minus_two])]), 4),
    );
    push(
        cases,
        "rubi-2 exp binomial: (1/3+exp(2x))^5",
        power(&sum([rational(1, 3), doubled]), 5),
    );
}

fn exponential_polynomials(x: &Expr, cases: &mut Vec<(String, Expr)>) {
    let exp_u = |offset: i64, slope: i64| call("exp", &affine(x, integer(offset), integer(slope)));
    push(
        cases,
        "rubi-2 exp polynomial: (1+2x)exp(x)",
        product([affine(x, integer(1), integer(2)), exp_u(0, 1)]),
    );
    push(
        cases,
        "rubi-2 exp polynomial: (2+3x)^2 exp(1+2x)",
        product([power(&affine(x, integer(2), integer(3)), 2), exp_u(1, 2)]),
    );
    push(
        cases,
        "rubi-2 exp polynomial: (1-x)^3 exp(-x/2)",
        product([
            power(&affine(x, integer(1), integer(-1)), 3),
            call("exp", &affine(x, integer(0), rational(-1, 2))),
        ]),
    );
    push(
        cases,
        "rubi-2 exp polynomial: (3+5x)^4 exp(2+3x)",
        product([power(&affine(x, integer(3), integer(5)), 4), exp_u(2, 3)]),
    );
    push(
        cases,
        "rubi-2 exp polynomial: (2+x/2)^5 exp(1-x)",
        product([
            power(&affine(x, integer(2), rational(1, 2)), 5),
            exp_u(1, -1),
        ]),
    );
    push(
        cases,
        "rubi-2 exp polynomial: (1-2x)^2 exp(3x)",
        product([power(&affine(x, integer(1), integer(-2)), 2), exp_u(0, 3)]),
    );
    push(
        cases,
        "rubi-2 exp polynomial: (3-x)^4 exp(1+x)",
        product([power(&affine(x, integer(3), integer(-1)), 4), exp_u(1, 1)]),
    );
    push(
        cases,
        "rubi-2 exp polynomial: (2+5x)^3 exp(-2x)",
        product([power(&affine(x, integer(2), integer(5)), 3), exp_u(0, -2)]),
    );
    push(
        cases,
        "rubi-2 exp polynomial: (1+x/3)^6 exp(x/3)",
        product([
            power(&affine(x, integer(1), rational(1, 3)), 6),
            call("exp", &affine(x, integer(0), rational(1, 3))),
        ]),
    );
    push(
        cases,
        "rubi-2 exp polynomial: (4+7x)^2 exp(2-x)",
        product([power(&affine(x, integer(4), integer(7)), 2), exp_u(2, -1)]),
    );
    push(
        cases,
        "rubi-2 exp polynomial: (1-3x)^5 exp(x)",
        product([power(&affine(x, integer(1), integer(-3)), 5), exp_u(0, 1)]),
    );
    push(
        cases,
        "rubi-2 exp polynomial: (2+3x)^6 exp(1+2x)",
        product([power(&affine(x, integer(2), integer(3)), 6), exp_u(1, 2)]),
    );
}

fn logarithmic_polynomials(x: &Expr, cases: &mut Vec<(String, Expr)>) {
    let poly = |offset_num: i64, offset_den: i64, slope_num: i64, slope_den: i64| {
        affine(
            x,
            rational(offset_num, offset_den),
            rational(slope_num, slope_den),
        )
    };
    let log_affine =
        |offset: i64, slope: i64| call("log", &affine(x, integer(offset), integer(slope)));
    push(
        cases,
        "rubi-3 log polynomial: (1+2x)log(3+x)",
        product([poly(1, 1, 2, 1), log_affine(3, 1)]),
    );
    push(
        cases,
        "rubi-3 log polynomial: (2+3x)^2 log(1+2x)",
        product([power(&poly(2, 1, 3, 1), 2), log_affine(1, 2)]),
    );
    push(
        cases,
        "rubi-3 log polynomial: (1-x)^3 log(2-x)",
        product([power(&poly(1, 1, -1, 1), 3), log_affine(2, -1)]),
    );
    push(
        cases,
        "rubi-3 log polynomial: (3+5x)^4 log(1+x)",
        product([power(&poly(3, 1, 5, 1), 4), log_affine(1, 1)]),
    );
    push(
        cases,
        "rubi-3 log polynomial: (2+x/2)^5 log(3+2x)",
        product([power(&poly(2, 1, 1, 2), 5), log_affine(3, 2)]),
    );
    push(
        cases,
        "rubi-3 log polynomial: (1-2x)^2 log(1+x)^2",
        product([power(&poly(1, 1, -2, 1), 2), power(&log_affine(1, 1), 2)]),
    );
    push(
        cases,
        "rubi-3 log polynomial: (2+3x)^3 log(2+x)^2",
        product([power(&poly(2, 1, 3, 1), 3), power(&log_affine(2, 1), 2)]),
    );
    push(
        cases,
        "rubi-3 log polynomial: (1-x)^4 log(1+2x)^3",
        product([power(&poly(1, 1, -1, 1), 4), power(&log_affine(1, 2), 3)]),
    );
    push(
        cases,
        "rubi-3 log polynomial: (2+x)^5 log(3-x)^2",
        product([power(&poly(2, 1, 1, 1), 5), power(&log_affine(3, -1), 2)]),
    );
    push(
        cases,
        "rubi-3 log polynomial: (3+2x)^2 log(1+x)^3",
        product([power(&poly(3, 1, 2, 1), 2), power(&log_affine(1, 1), 3)]),
    );
    push(
        cases,
        "rubi-3 log polynomial: (1+2x)log(2+3x)^4",
        product([poly(1, 1, 2, 1), power(&log_affine(2, 3), 4)]),
    );
    push(
        cases,
        "rubi-3 log polynomial: (2-x)^3 log(1+x)^4",
        product([power(&poly(2, 1, -1, 1), 3), power(&log_affine(1, 1), 4)]),
    );
    push(
        cases,
        "rubi-3 log polynomial: (1+3x)^4 log(2+x)^3",
        product([power(&poly(1, 1, 3, 1), 4), power(&log_affine(2, 1), 3)]),
    );
    push(
        cases,
        "rubi-3 log polynomial: (2+5x)^2 log(1+x/2)^2",
        product([
            power(&poly(2, 1, 5, 1), 2),
            power(&call("log", &affine(x, integer(1), rational(1, 2))), 2),
        ]),
    );
    push(
        cases,
        "rubi-3 log polynomial: (1-x/3)^3 log(3+2x)^2",
        product([power(&poly(1, 1, -1, 3), 3), power(&log_affine(3, 2), 2)]),
    );
    push(
        cases,
        "rubi-3 log polynomial: (3+x)^4 log(4+x)^3",
        product([power(&poly(3, 1, 1, 1), 4), power(&log_affine(4, 1), 3)]),
    );
    push(
        cases,
        "rubi-3 log polynomial: (2+3x)^5 log(1+2x)^2",
        product([power(&poly(2, 1, 3, 1), 5), power(&log_affine(1, 2), 2)]),
    );
    push(
        cases,
        "rubi-3 log polynomial: (1+4x)^2 log(2+3x)^3",
        product([power(&poly(1, 1, 4, 1), 2), power(&log_affine(2, 3), 3)]),
    );
    push(
        cases,
        "rubi-3 log polynomial: (2-x/2)^4 log(3+x)^2",
        product([power(&poly(2, 1, -1, 2), 4), power(&log_affine(3, 1), 2)]),
    );
    push(
        cases,
        "rubi-3 log polynomial: (1+2x)^3 log(1+x)^5",
        product([power(&poly(1, 1, 2, 1), 3), power(&log_affine(1, 1), 5)]),
    );
}

fn logarithmic_binomials(x: &Expr, cases: &mut Vec<(String, Expr)>) {
    push(
        cases,
        "rubi-3 monomial log binomial: x log(1+x^2/3)",
        product([
            x.clone(),
            call(
                "log",
                &sum([integer(1), product([rational(1, 3), power(x, 2)])]),
            ),
        ]),
    );
    push(
        cases,
        "rubi-3 monomial log binomial: x^3 log(2+3x^2)",
        product([
            power(x, 3),
            call(
                "log",
                &sum([integer(2), product([integer(3), power(x, 2)])]),
            ),
        ]),
    );
    push(
        cases,
        "rubi-3 monomial log binomial: x^5 log(1+x^2/2)",
        product([
            power(x, 5),
            call(
                "log",
                &sum([integer(1), product([rational(1, 2), power(x, 2)])]),
            ),
        ]),
    );
    push(
        cases,
        "rubi-3 monomial log binomial: x^7 log(3+x^2)",
        product([power(x, 7), call("log", &sum([integer(3), power(x, 2)]))]),
    );
    push(
        cases,
        "rubi-3 monomial log binomial: x^2 log(1+2x^3)",
        product([
            power(x, 2),
            call(
                "log",
                &sum([integer(1), product([integer(2), power(x, 3)])]),
            ),
        ]),
    );
    push(
        cases,
        "rubi-3 monomial log binomial: x^5 log(3+x^3)",
        product([power(x, 5), call("log", &sum([integer(3), power(x, 3)]))]),
    );
    push(
        cases,
        "rubi-3 monomial log binomial: x^8 log(2+x^3/3)",
        product([
            power(x, 8),
            call(
                "log",
                &sum([integer(2), product([rational(1, 3), power(x, 3)])]),
            ),
        ]),
    );
    push(
        cases,
        "rubi-3 monomial log binomial: x^11 log(1+x^3)",
        product([power(x, 11), call("log", &sum([integer(1), power(x, 3)]))]),
    );
    push(
        cases,
        "rubi-3 monomial log binomial: x^3 log(1+x^4)",
        product([power(x, 3), call("log", &sum([integer(1), power(x, 4)]))]),
    );
    push(
        cases,
        "rubi-3 monomial log binomial: x^7 log(2+3x^4)",
        product([
            power(x, 7),
            call(
                "log",
                &sum([integer(2), product([integer(3), power(x, 4)])]),
            ),
        ]),
    );
    push(
        cases,
        "rubi-3 monomial log binomial: x^4 log(1+x^5)",
        product([power(x, 4), call("log", &sum([integer(1), power(x, 5)]))]),
    );
    push(
        cases,
        "rubi-3 monomial log binomial: x^9 log(2+x^5)",
        product([power(x, 9), call("log", &sum([integer(2), power(x, 5)]))]),
    );
    push(
        cases,
        "rubi-3 monomial log binomial: x^5 log(1+x^6)",
        product([power(x, 5), call("log", &sum([integer(1), power(x, 6)]))]),
    );
    push(
        cases,
        "rubi-3 monomial log binomial: x log(3+2x^2)",
        product([
            x.clone(),
            call(
                "log",
                &sum([integer(3), product([integer(2), power(x, 2)])]),
            ),
        ]),
    );
}

fn push(cases: &mut Vec<(String, Expr)>, name: &str, expression: Expr) {
    cases.push((name.to_owned(), expression));
}

fn call(name: &str, argument: &Expr) -> Expr {
    Expr::apply(name, [argument.clone()])
}

fn sum(arguments: impl IntoIterator<Item = Expr>) -> Expr {
    Expr::add(arguments)
}

fn product(arguments: impl IntoIterator<Item = Expr>) -> Expr {
    Expr::mul(arguments)
}

fn neg(value: Expr) -> Expr {
    Expr::mul([integer(-1), value])
}

fn affine(x: &Expr, offset: Expr, slope: Expr) -> Expr {
    Expr::add([offset, Expr::mul([slope, x.clone()])])
}

fn integer(value: i64) -> Expr {
    Expr::integer(value)
}

fn rational(numerator: i64, denominator: i64) -> Expr {
    Expr::rational(numerator, denominator).expect("nonzero fixture denominator")
}

fn power(base: &Expr, exponent: i64) -> Expr {
    Expr::pow(base.clone(), exponent).expect("valid fixture power")
}

fn rational_power(base: &Expr, numerator: i64, denominator: i64) -> Expr {
    Expr::pow_rational(
        base.clone(),
        BigRational::new(numerator.into(), denominator.into()),
    )
    .expect("valid fixture rational power")
}
