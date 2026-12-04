use num_rational::BigRational;
use symrs_core::Expr;

pub(super) fn cases() -> Vec<(String, Expr)> {
    let x = Expr::symbol("x");
    let mut cases = Vec::new();
    cases.extend(binomial_expansions(&x));
    cases.extend(chebyshev_substitutions(&x));
    cases.extend(quadratic_radical_moments(&x));
    cases.extend(quadratic_high_numerators(&x));
    cases
}

fn binomial_expansions(x: &Expr) -> impl IntoIterator<Item = (String, Expr)> {
    let cases = [
        (
            "binomial square expansion over a quintic monomial",
            mul([power(x, 5), power(&add([one(), power(x, 3)]), 2)]),
        ),
        (
            "binomial cube expansion over an inverse cubic monomial",
            mul([power(x, -3), power(&add([one(), power(x, 2)]), 3)]),
        ),
        (
            "linear binomial fourth power",
            power(&add([integer(2), mul([integer(3), x.clone()])]), 4),
        ),
        (
            "binomial fifth power times a quadratic monomial",
            mul([power(x, 2), power(&add([integer(2), power(x, 2)]), 5)]),
        ),
        (
            "linear binomial sixth power over a square",
            mul([power(x, -2), power(&add([one(), x.clone()]), 6)]),
        ),
        (
            "binomial cube expansion with a quartic binomial",
            mul([power(x, 3), power(&add([one(), power(x, 4)]), 3)]),
        ),
        (
            "linear binomial fifth power with a quartic monomial",
            mul([
                power(x, 4),
                power(&add([integer(2), mul([integer(3), x.clone()])]), 5),
            ]),
        ),
        (
            "binomial cube-root substitution",
            mul([
                power(x, 5),
                rational_power(&add([one(), power(x, 2)]), 1, 3),
            ]),
        ),
        (
            "binomial reciprocal cube-root substitution",
            mul([
                power(x, 8),
                rational_power(&add([one(), power(x, 3)]), -1, 3),
            ]),
        ),
        (
            "inverse monomial with an integer binomial power",
            mul([power(x, -1), power(&add([integer(2), power(x, 2)]), 2)]),
        ),
        (
            "binomial square-root substitution over a cubic binomial",
            mul([
                power(x, 5),
                rational_power(&add([one(), power(x, 3)]), 1, 2),
            ]),
        ),
        (
            "binomial quartic-root substitution",
            mul([
                power(x, 7),
                rational_power(&add([one(), power(x, 4)]), 3, 4),
            ]),
        ),
        (
            "affine binomial reciprocal squared with a simple pole at x",
            mul([power(x, -2), power(&affine(x, 2, 3), -3)]),
        ),
        (
            "quadratic binomial reciprocal with a fifth-order pole at x",
            mul([power(x, -5), power(&add([one(), power(x, 2)]), -2)]),
        ),
        (
            "cubic binomial reciprocal with a pole at x",
            mul([power(x, -1), power(&add([one(), power(x, 3)]), -2)]),
        ),
        (
            "binomial reciprocal fourth power with a pole at x",
            mul([power(x, -3), power(&add([integer(2), power(x, 2)]), -4)]),
        ),
    ];
    cases
        .into_iter()
        .map(|(name, expression)| (name.to_string(), expression))
}

fn chebyshev_substitutions(x: &Expr) -> impl IntoIterator<Item = (String, Expr)> {
    let cases = [
        (
            "chebyshev single negative sum with a cube root",
            mul([
                power(x, -2),
                rational_power(&add([one(), power(x, 3)]), -2, 3),
            ]),
        ),
        (
            "chebyshev single negative sum with a fourth root",
            mul([
                power(x, -2),
                rational_power(&add([one(), power(x, 4)]), -3, 4),
            ]),
        ),
        (
            "chebyshev single negative sum with a fifth root",
            mul([
                power(x, -3),
                rational_power(&add([one(), power(x, 5)]), -3, 5),
            ]),
        ),
        (
            "chebyshev single negative sum with symbolic coefficients",
            mul([
                power(x, -2),
                rational_power(&add([integer(2), mul([integer(3), power(x, 3)])]), -2, 3),
            ]),
        ),
        (
            "chebyshev single negative sum with a sixth root",
            mul([
                power(x, -2),
                rational_power(&add([one(), power(x, 6)]), -5, 6),
            ]),
        ),
        (
            "chebyshev single negative sum with a composite sixth root",
            mul([
                power(x, -3),
                rational_power(&add([one(), power(x, 6)]), -2, 3),
            ]),
        ),
        (
            "chebyshev single negative sum with a quartic root",
            mul([
                power(x, -4),
                rational_power(&add([one(), power(x, 4)]), -1, 4),
            ]),
        ),
        (
            "chebyshev two-term negative sum with a cube root",
            mul([
                power(x, -2),
                rational_power(&add([one(), power(x, 3)]), -5, 3),
            ]),
        ),
        (
            "chebyshev two-term negative sum with a fourth root",
            mul([
                power(x, -3),
                rational_power(&add([one(), power(x, 4)]), -3, 2),
            ]),
        ),
        (
            "chebyshev three-term negative sum with a cube root",
            mul([
                power(x, -5),
                rational_power(&add([one(), power(x, 3)]), -2, 3),
            ]),
        ),
        (
            "chebyshev three-term negative sum with a quintic root",
            mul([
                power(x, -2),
                rational_power(&add([one(), power(x, 3)]), -8, 3),
            ]),
        ),
        (
            "chebyshev two-term negative sum with a fifth root",
            mul([
                power(x, -3),
                rational_power(&add([one(), power(x, 5)]), -8, 5),
            ]),
        ),
    ];
    cases
        .into_iter()
        .map(|(name, expression)| (name.to_string(), expression))
}

fn quadratic_radical_moments(x: &Expr) -> impl IntoIterator<Item = (String, Expr)> {
    let positive = add([one(), power(x, 2)]);
    let mixed = add([integer(2), mul([integer(3), x.clone()]), power(x, 2)]);
    let shifted = add([power(x, 2), mul([integer(2), x.clone()]), integer(2)]);
    let cases = [
        (
            "quadratic radical moment of order two",
            mul([power(x, 2), rational_power(&positive, 1, 2)]),
        ),
        (
            "quadratic radical moment of order three",
            mul([power(x, 3), rational_power(&positive, 1, 2)]),
        ),
        (
            "quadratic radical moment of order five with a linear term",
            mul([power(x, 5), rational_power(&mixed, 1, 2)]),
        ),
        (
            "quadratic radical moment of order four",
            mul([power(x, 4), rational_power(&positive, 1, 2)]),
        ),
        (
            "quadratic radical moment of order seven",
            mul([power(x, 7), rational_power(&positive, 1, 2)]),
        ),
        (
            "quadratic radical moment of order six with a shifted quadratic",
            mul([power(x, 6), rational_power(&shifted, 1, 2)]),
        ),
        (
            "inverse radical moment with a square-root quadratic",
            mul([power(x, -1), rational_power(&positive, 1, 2)]),
        ),
        (
            "inverse radical moment of order two",
            mul([power(x, -2), rational_power(&positive, 1, 2)]),
        ),
        (
            "inverse radical moment of order three with a linear term",
            mul([power(x, -3), rational_power(&mixed, 1, 2)]),
        ),
        (
            "inverse radical moment of order four",
            mul([power(x, -4), rational_power(&positive, 1, 2)]),
        ),
        (
            "inverse radical moment of order two with a shifted quadratic",
            mul([power(x, -2), rational_power(&shifted, 1, 2)]),
        ),
        (
            "quadratic radical quotient moment of order two",
            mul([power(x, -2), rational_power(&positive, -1, 2)]),
        ),
        (
            "quadratic radical quotient moment of order three",
            mul([power(x, -3), rational_power(&positive, -1, 2)]),
        ),
        (
            "quadratic radical quotient moment of order four",
            mul([power(x, -4), rational_power(&positive, -1, 2)]),
        ),
        (
            "quadratic radical quotient moment with a shifted quadratic",
            mul([power(x, -3), rational_power(&shifted, -1, 2)]),
        ),
        (
            "quadratic radical quotient moment of order two with a shifted quadratic",
            mul([power(x, -2), rational_power(&shifted, -1, 2)]),
        ),
        (
            "inverse radical logarithm of a positive quadratic",
            mul([power(x, -1), rational_power(&positive, -1, 2)]),
        ),
        (
            "inverse radical logarithm of a translated quadratic",
            mul([
                power(x, -1),
                rational_power(&add([integer(4), power(x, 2)]), -1, 2),
            ]),
        ),
        (
            "inverse radical arcsine of an exterior quadratic",
            mul([
                power(x, -1),
                rational_power(&add([power(x, 2), integer(-4)]), -1, 2),
            ]),
        ),
        (
            "inverse radical arcsine of a scaled exterior quadratic",
            mul([
                power(x, -1),
                rational_power(&add([mul([integer(2), power(x, 2)]), integer(-3)]), -1, 2),
            ]),
        ),
    ];
    cases
        .into_iter()
        .map(|(name, expression)| (name.to_string(), expression))
}

fn quadratic_high_numerators(x: &Expr) -> impl IntoIterator<Item = (String, Expr)> {
    let positive = add([one(), power(x, 2)]);
    let shifted = add([power(x, 2), mul([integer(2), x.clone()]), integer(2)]);
    let cubic = add([
        power(x, 3),
        mul([integer(2), power(x, 2)]),
        mul([integer(-1), x.clone()]),
        one(),
    ]);
    let quartic = add([
        power(x, 4),
        power(x, 3),
        mul([integer(-2), x.clone()]),
        one(),
    ]);
    let cases = [
        (
            "cubic numerator over a quadratic square",
            mul([cubic.clone(), power(&positive, -2)]),
        ),
        (
            "quartic monomial over a quadratic cube",
            mul([power(x, 4), power(&positive, -3)]),
        ),
        (
            "cubic monomial over a three-halves quadratic power",
            mul([power(x, 3), rational_power(&positive, -3, 2)]),
        ),
        (
            "cubic numerator over a five-halves shifted quadratic",
            mul([
                add([
                    mul([integer(2), power(x, 3)]),
                    mul([integer(-1), x.clone()]),
                    integer(4),
                ]),
                rational_power(&shifted, -5, 2),
            ]),
        ),
        (
            "sixth monomial over a quadratic square",
            mul([power(x, 6), power(&add([integer(2), power(x, 2)]), -2)]),
        ),
        (
            "quartic numerator over a quadratic cube",
            mul([quartic, power(&positive, -3)]),
        ),
    ];
    cases
        .into_iter()
        .map(|(name, expression)| (name.to_string(), expression))
}

fn affine(x: &Expr, offset: i64, slope: i64) -> Expr {
    add([integer(offset), mul([integer(slope), x.clone()])])
}

fn add(args: impl IntoIterator<Item = Expr>) -> Expr {
    Expr::add(args)
}

fn mul(args: impl IntoIterator<Item = Expr>) -> Expr {
    Expr::mul(args)
}

fn integer(value: i64) -> Expr {
    Expr::integer(value)
}

fn one() -> Expr {
    Expr::integer(1)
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
