use symrs_core::{ExactConstant, Expr};

use super::{affine, call, integer, power, quadratic, rational};

type Case = (String, Expr);

pub(crate) fn cases() -> Vec<Case> {
    let x = Expr::symbol("x");
    let mut cases = Vec::new();
    for (a, b, c) in [
        (-1, 0, 0),
        (-2, 0, 0),
        (-4, 0, 2),
        (1, 0, 0),
        (3, 0, -2),
        (-4, 4, 1),
        (-2, -3, 1),
        (2, 4, -1),
        (1, 3, 2),
    ] {
        let argument = quadratic(&x, c, b, a);
        cases.push((format!("Gaussian {a},{b},{c}"), call("exp", &argument)));
    }
    for (m, a, b, c) in [
        (1, 2, 0, 3),
        (2, -1, 0, 0),
        (4, -2, 0, 0),
        (6, -3, 0, 0),
        (2, 1, 0, 0),
        (3, 2, 0, 0),
        (5, 1, 0, 0),
        (7, -2, 0, 0),
        (1, -2, 3, 1),
        (2, 1, 2, -1),
        (3, -1, 2, 0),
        (4, -2, 3, 1),
    ] {
        let argument = quadratic(&x, c, b, a);
        cases.push((
            format!("quadratic exponential moment {m},{a},{b},{c}"),
            Expr::mul([power(&x, m), call("exp", &argument)]),
        ));
    }
    let pi = Expr::exact_constant(ExactConstant::Pi);
    for head in ["sin", "cos"] {
        for (index, a) in [
            integer(1),
            integer(2),
            integer(-3),
            Expr::mul([rational(1, 2), pi.clone()]),
        ]
        .into_iter()
        .enumerate()
        {
            cases.push((
                format!("Fresnel {head} {index}"),
                call(head, &Expr::mul([a, power(&x, 2)])),
            ));
        }
    }
    for head in ["exp", "sin", "cos", "sinh", "cosh"] {
        for slope in [1, 3, -2] {
            cases.push((
                format!("special {head} over x {slope}"),
                Expr::mul([power(&x, -1), call(head, &affine(&x, 0, slope))]),
            ));
        }
    }
    cases.push((
        "shifted exponential integral".into(),
        Expr::mul([power(&x, -1), call("exp", &affine(&x, 2, 3))]),
    ));
    for (a, b) in [(0, 1), (0, 2), (0, -3), (1, 1), (2, -1)] {
        cases.push((
            format!("reciprocal affine logarithm {a},{b}"),
            power(&call("log", &affine(&x, a, b)), -1),
        ));
    }
    for b in [-3, -1, 1, 2] {
        cases.push((
            format!("dilogarithm scale {b}"),
            Expr::mul([power(&x, -1), call("log", &affine(&x, 1, b))]),
        ));
    }
    for (m, n) in [(-2, -1), (-3, -2), (-4, -3), (2, -1), (3, -3)] {
        let logarithm = call("log", &x);
        cases.push((
            format!("exponential integral after logarithmic substitution {m},{n}"),
            Expr::mul([power(&x, m), power(&logarithm, n)]),
        ));
    }
    cases
}

pub(super) fn exponential_cases() -> Vec<Case> {
    let x = Expr::symbol("x");
    let mut cases = Vec::new();
    for head in ["sin", "cos", "sinh", "cosh"] {
        for (a, b, c, d) in [(0, 2, 0, 3), (1, -1, 2, 2), (0, 3, 1, -3), (2, 1, -1, 1)] {
            let exponential = call("exp", &affine(&x, a, b));
            let harmonic = call(head, &affine(&x, c, d));
            let harmonic = if matches!(head, "sin" | "cos") {
                power(&harmonic, 2)
            } else {
                harmonic
            };
            cases.push((
                format!("exponential {head} product {a},{b};{c},{d}"),
                Expr::mul([exponential, harmonic]),
            ));
        }
    }
    for (a, b, c, d) in [(1, 1, 0, 1), (2, 3, 0, 2), (4, -2, 1, 1), (-3, 1, 0, -1)] {
        let exponential = call("exp", &affine(&x, c, d));
        let denominator = Expr::add([integer(a), Expr::mul([integer(b), exponential.clone()])]);
        for k in [1, 2, 3] {
            let reciprocal = power(&denominator, -k);
            cases.push((
                format!("reciprocal affine exponential {a},{b},{c},{d};{k}"),
                reciprocal.clone(),
            ));
            cases.push((
                format!("exponential substitution {a},{b},{c},{d};{k}"),
                Expr::mul([exponential.clone(), reciprocal]),
            ));
        }
    }
    let shifted_numerator = call("exp", &affine(&x, 1, 2));
    let denominator = Expr::add([integer(2), call("exp", &affine(&x, 0, 2))]);
    cases.push((
        "exponential substitution with differing offsets".into(),
        Expr::mul([shifted_numerator, power(&denominator, -2)]),
    ));
    cases
}
