use num_rational::BigRational;
use symrs_core::Expr;

pub(super) fn cases() -> Vec<(String, Expr)> {
    let x = Expr::symbol("x");
    [
        algebraic(&x),
        exponential(&x),
        logarithmic(&x),
        circular(&x),
        inverse(&x),
        hyperbolic(&x),
    ]
    .into_iter()
    .flatten()
    .collect()
}

fn algebraic(x: &Expr) -> Vec<(String, Expr)> {
    let mut cases = Vec::new();
    for k in 2..=5 {
        cases.push(case(
            "linear-moment-identity",
            k,
            Expr::mul([power(affine(x, 1, 1), 1, 2), affine(x, 2 * k, 5 * k)]),
        ));
        cases.push(case(
            "linear-pair-exponent-balance",
            k,
            Expr::mul([
                power(affine(x, k, 1), -3, 2),
                power(affine(x, 2 * k + 1, 2), -1, 2),
            ]),
        ));
        cases.push(case(
            "quadratic-pair-moment-identity",
            k,
            Expr::mul([
                power(polynomial(x, &[1, 0, 1]), 1, 2),
                polynomial(x, &[k, 0, 4 * k]),
            ]),
        ));
        cases.push(case(
            "quartic-split-reciprocal",
            k,
            power(polynomial(x, &[k + 11, 0, k + 12, 0, 1]), -1, 1),
        ));
    }
    for (a, b, c) in [(2, 1, 3), (3, -1, 2), (7, 5, 3)] {
        cases.push(case(
            "quadratic-derivative-numerator",
            a,
            Expr::mul([affine(x, b, 2 * c), power(polynomial(x, &[a, b, c]), 3, 2)]),
        ));
    }
    cases
}

fn exponential(x: &Expr) -> Vec<(String, Expr)> {
    let mut cases = Vec::new();
    for m in [-4, -3, -2, 2, 3, 4] {
        cases.push(case(
            "affine-exp-moment",
            m,
            Expr::mul([power(affine(x, 2, 1), m, 1), apply("exp", affine(x, 1, -1))]),
        ));
    }
    for k in 2..=4 {
        cases.push(case(
            "exp-binomial-moment",
            k,
            Expr::mul([
                power(affine(x, 3, -1), 2, 1),
                power(
                    Expr::add([Expr::integer(2), apply("exp", affine(x, 1, 1))]),
                    k,
                    1,
                ),
            ]),
        ));
    }
    for k in [-2, -1, 1, 2] {
        let shifted_square = Expr::mul([Expr::integer(k), power(affine(x, 2, 3), 2, 1)]);
        cases.push(case(
            "double-shift-gaussian",
            k,
            apply("exp", Expr::add([Expr::integer(3), shifted_square])),
        ));
    }
    cases
}

fn logarithmic(x: &Expr) -> Vec<(String, Expr)> {
    let mut cases = Vec::new();
    for n in 2..=5 {
        let logarithm = apply("log", Expr::mul([Expr::integer(2), power(x.clone(), n, 1)]));
        let shifted = Expr::add([
            Expr::integer(3),
            Expr::mul([Expr::integer(2), logarithm.clone()]),
        ]);
        cases.push(case("log-power-monomial", n, logarithm));
        cases.push(case(
            "moment-shifted-log-square",
            n,
            Expr::mul([power(x.clone(), 2, 1), power(shifted.clone(), 2, 1)]),
        ));
        cases.push(case(
            "log-monomial-substitution",
            n,
            Expr::mul([power(x.clone(), -1, 1), power(shifted, -2, 1)]),
        ));
        let binomial = Expr::add([
            Expr::integer(1),
            Expr::mul([Expr::integer(2), power(x.clone(), n, 1)]),
        ]);
        cases.push(case(
            "log-binomial-dilogarithm",
            n,
            Expr::mul([power(x.clone(), -1, 1), apply("log", binomial)]),
        ));
    }
    cases
}

fn circular(x: &Expr) -> Vec<(String, Expr)> {
    let mut cases = Vec::new();
    for k in 2..=5 {
        let u = affine(x, 1, k);
        let sine = apply("sin", u.clone());
        let shifted = Expr::add([Expr::integer(k), Expr::mul([Expr::integer(k), sine])]);
        cases.push(case(
            "resonant-sine-square-root",
            k,
            power(shifted.clone(), 1, 2),
        ));
        cases.push(case(
            "cosine-weighted-sine-reduction",
            k,
            Expr::mul([power(apply("cos", u), 2, 1), power(shifted, -1, 2)]),
        ));
    }
    cases
}

fn inverse(x: &Expr) -> Vec<(String, Expr)> {
    let mut cases = Vec::new();
    for (head, tag) in [("ArcSin", "arcsine"), ("ArcCos", "arccosine")] {
        for n in [-2, 2, 3, 4] {
            let angle = apply(head, Expr::mul([Expr::integer(2), x.clone()]));
            let shifted = Expr::add([Expr::integer(5), Expr::mul([Expr::integer(2), angle])]);
            cases.push(case(
                tag,
                n,
                Expr::mul([
                    power(shifted, n, 1),
                    power(polynomial(x, &[7, 0, -28]), -1, 2),
                ]),
            ));
        }
    }
    cases
}

fn hyperbolic(x: &Expr) -> Vec<(String, Expr)> {
    ["sinh", "cosh"]
        .into_iter()
        .flat_map(|head| {
            [1, 2].map(|slope| case(head, slope, apply(head, polynomial(x, &[2, 0, slope]))))
        })
        .collect()
}

fn case(label: &str, parameter: i64, integrand: Expr) -> (String, Expr) {
    (format!("rubi-source-{label}-{parameter}"), integrand)
}

fn affine(x: &Expr, offset: i64, slope: i64) -> Expr {
    polynomial(x, &[offset, slope])
}

fn polynomial(x: &Expr, coefficients: &[i64]) -> Expr {
    Expr::add(
        coefficients
            .iter()
            .copied()
            .enumerate()
            .filter(|&(_, c)| c != 0)
            .map(|(n, c)| {
                if n == 0 {
                    Expr::integer(c)
                } else {
                    Expr::mul([Expr::integer(c), Expr::pow(x.clone(), n).unwrap()])
                }
            }),
    )
}

fn power(base: Expr, numerator: i64, denominator: i64) -> Expr {
    Expr::pow_rational(base, BigRational::new(numerator.into(), denominator.into())).unwrap()
}

fn apply(head: &str, argument: Expr) -> Expr {
    Expr::apply(head, [argument])
}
