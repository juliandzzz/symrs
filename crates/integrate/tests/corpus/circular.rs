use symrs_core::Expr;

use super::{affine, call, integer, power};

pub(super) fn cases() -> Vec<(String, Expr)> {
    let x = Expr::symbol("x");
    let mut cases = Vec::new();
    let reciprocal = |denominator: Expr| power(&denominator, -1);

    let linear_argument = affine(&x, 2, -3);
    for (index, (a, b)) in [(2, 1), (1, 2), (1, 1), (4, -1), (-2, 1)]
        .into_iter()
        .enumerate()
    {
        for head in ["sin", "cos"] {
            let denominator = Expr::add([
                integer(a),
                Expr::mul([integer(b), call(head, &linear_argument)]),
            ]);
            cases.push((
                format!("half-angle {head} linear {index}"),
                reciprocal(denominator),
            ));
        }
    }

    let mixed_argument = affine(&x, -2, 1);
    for (index, (a, b, c)) in [
        (3, 2, 1),
        (5, -2, 1),
        (1, 2, 1),
        (2, 1, 2),
        (5, 3, 4),
        (2, 2, 1),
        (3, -1, -2),
        (1, 0, 1),
        (4, -3, 2),
    ]
    .into_iter()
    .enumerate()
    {
        let denominator = Expr::add([
            integer(a),
            Expr::mul([integer(b), call("sin", &mixed_argument)]),
            Expr::mul([integer(c), call("cos", &mixed_argument)]),
        ]);
        cases.push((
            format!("half-angle mixed linear {index}"),
            reciprocal(denominator),
        ));
    }

    let quadratic_argument = affine(&x, 0, 2);
    for (index, (a, b)) in [(2, 3), (2, -3), (4, 1)].into_iter().enumerate() {
        let denominator = Expr::add([
            Expr::mul([integer(a), power(&call("sin", &quadratic_argument), 2)]),
            Expr::mul([integer(b), power(&call("cos", &quadratic_argument), 2)]),
        ]);
        cases.push((
            format!("half-angle sine cosine squares {index}"),
            reciprocal(denominator),
        ));
    }

    for (index, (constant, a, b)) in [(1, 2, 3), (4, -1, 2)].into_iter().enumerate() {
        let denominator = Expr::add([
            integer(constant),
            Expr::mul([integer(a), power(&call("sin", &quadratic_argument), 2)]),
            Expr::mul([integer(b), power(&call("cos", &quadratic_argument), 2)]),
        ]);
        cases.push((
            format!("half-angle shifted sine cosine squares {index}"),
            reciprocal(denominator),
        ));
    }
    for (index, (a, b)) in [(2, 3), (1, -3), (0, 3)].into_iter().enumerate() {
        let denominator = Expr::add([
            integer(a),
            Expr::mul([integer(b), power(&call("sin", &quadratic_argument), 2)]),
        ]);
        cases.push((
            format!("half-angle sine square offset {index}"),
            reciprocal(denominator),
        ));
    }
    for (index, (a, b)) in [(2, 3), (1, -3), (0, 3)].into_iter().enumerate() {
        let denominator = Expr::add([
            integer(a),
            Expr::mul([integer(b), power(&call("cos", &quadratic_argument), 2)]),
        ]);
        cases.push((
            format!("half-angle cosine square offset {index}"),
            reciprocal(denominator),
        ));
    }

    for (index, (m, head, a, b)) in [
        (1, "sin", 2, -3),
        (2, "cos", -1, 2),
        (3, "sin", 1, 1),
        (4, "cos", 0, -2),
        (5, "sin", -2, 1),
        (6, "cos", 3, -1),
    ]
    .into_iter()
    .enumerate()
    {
        let integrand = Expr::mul([power(&x, m), call(head, &affine(&x, a, b))]);
        cases.push((format!("monomial times {head} {index}"), integrand));
    }

    let signed_argument = affine(&x, 1, -1);
    let signed_sine = call("sin", &signed_argument);
    let signed_cosine = call("cos", &signed_argument);
    for (index, (m, n)) in [(-2, 1), (1, -2), (-2, -1), (2, -3), (-3, 2)]
        .into_iter()
        .enumerate()
    {
        let integrand = Expr::mul([power(&signed_sine, m), power(&signed_cosine, n)]);
        cases.push((format!("signed sine cosine powers {index}"), integrand));
    }
    for (index, (m, n)) in [(-1, -1), (-2, -2)].into_iter().enumerate() {
        let integrand = Expr::mul([power(&signed_sine, m), power(&signed_cosine, n)]);
        cases.push((format!("reciprocal sine cosine powers {index}"), integrand));
    }

    let tangent_argument = affine(&x, 3, -2);
    let tangent = call("tan", &tangent_argument);
    let secant = call("sec", &tangent_argument);
    for (index, (m, n)) in [(3, -3), (2, -3), (3, -2), (4, -3), (-2, 3), (-3, 2), (2, 4)]
        .into_iter()
        .enumerate()
    {
        let integrand = Expr::mul([power(&tangent, m), power(&secant, n)]);
        cases.push((format!("tan sec powers {index}"), integrand));
    }

    let cotangent_argument = affine(&x, -3, 2);
    let cotangent = call("cot", &cotangent_argument);
    let cosecant = call("csc", &cotangent_argument);
    for (index, (m, n)) in [(3, -3), (2, -3), (3, -2), (4, -3), (-2, 3), (-3, 2), (2, 4)]
        .into_iter()
        .enumerate()
    {
        let integrand = Expr::mul([power(&cotangent, m), power(&cosecant, n)]);
        cases.push((format!("cot csc powers {index}"), integrand));
    }

    let secant_argument = affine(&x, -1, 3);
    let secant = call("sec", &secant_argument);
    let cosecant = call("csc", &secant_argument);
    for (index, (m, n)) in [(2, 3), (3, 2), (2, 4), (4, 2), (-2, 3), (3, -2)]
        .into_iter()
        .enumerate()
    {
        let integrand = Expr::mul([power(&secant, m), power(&cosecant, n)]);
        cases.push((format!("sec csc powers {index}"), integrand));
    }

    cases
}
