use symrs_core::Expr;

pub(super) fn cases() -> Vec<(String, Expr)> {
    let x = Expr::symbol("x");
    vec![
        case(
            "x times arctangent",
            Expr::mul([x.clone(), call("ArcTan", &x)]),
        ),
        case(
            "x squared times arctangent of shifted argument",
            Expr::mul([power(&x, 2), call("ArcTan", &affine(&x, 1, 2))]),
        ),
        case(
            "x cubed times arctangent of reflected argument",
            Expr::mul([power(&x, 3), call("ArcTan", &affine(&x, 1, -1))]),
        ),
        case(
            "x fourth power times arctangent of scaled argument",
            Expr::mul([power(&x, 4), call("ArcTan", &scaled(&x, 1, 3))]),
        ),
        case(
            "x times arcsine",
            Expr::mul([x.clone(), call("ArcSin", &x)]),
        ),
        case(
            "x squared times arcsine of halved argument",
            Expr::mul([power(&x, 2), call("ArcSin", &scaled(&x, 1, 2))]),
        ),
        case(
            "x cubed times arcsine of shifted argument",
            Expr::mul([power(&x, 3), call("ArcSin", &affine(&x, 1, 1))]),
        ),
        case(
            "x squared times arccosine",
            Expr::mul([power(&x, 2), call("ArcCos", &x)]),
        ),
        case(
            "x times arccosine of shifted argument",
            Expr::mul([x.clone(), call("ArcCos", &affine(&x, -1, 2))]),
        ),
        case(
            "x times inverse hyperbolic sine",
            Expr::mul([x.clone(), call("ArcSinh", &x)]),
        ),
        case(
            "x squared times inverse hyperbolic sine of shifted argument",
            Expr::mul([power(&x, 2), call("ArcSinh", &affine(&x, 1, 2))]),
        ),
        case(
            "x cubed times inverse hyperbolic sine of scaled argument",
            Expr::mul([power(&x, 3), call("ArcSinh", &scaled(&x, 1, 2))]),
        ),
        case(
            "x times inverse hyperbolic cosine",
            Expr::mul([x.clone(), call("ArcCosh", &x)]),
        ),
        case(
            "x squared times inverse hyperbolic cosine of shifted argument",
            Expr::mul([power(&x, 2), call("ArcCosh", &affine(&x, 2, 1))]),
        ),
        case(
            "x cubed times inverse hyperbolic cosine of doubled argument",
            Expr::mul([power(&x, 3), call("ArcCosh", &affine(&x, 0, 2))]),
        ),
        case(
            "x times inverse hyperbolic tangent",
            Expr::mul([x.clone(), call("ArcTanh", &x)]),
        ),
        case(
            "x squared times inverse hyperbolic tangent of shifted argument",
            Expr::mul([power(&x, 2), call("ArcTanh", &affine(&x, 1, 2))]),
        ),
        case(
            "x cubed times inverse hyperbolic tangent of doubled argument",
            Expr::mul([power(&x, 3), call("ArcTanh", &affine(&x, 0, 2))]),
        ),
        case(
            "inverse hyperbolic cosine of shifted argument",
            call("ArcCosh", &affine(&x, 2, 1)),
        ),
        case(
            "arctangent over unit quadratic",
            Expr::mul([call("ArcTan", &x), power(&quadratic(&x, 1, 0, 1), -1)]),
        ),
        case(
            "arctangent of halved argument over quadratic with constant four",
            Expr::mul([
                call("ArcTan", &scaled(&x, 1, 2)),
                power(&quadratic(&x, 4, 0, 1), -1),
            ]),
        ),
        case(
            "arctangent of doubled argument over quadratic with constant one quarter",
            Expr::mul([
                call("ArcTan", &scaled(&x, 2, 1)),
                power(&Expr::add([power(&x, 2), rational(1, 4)]), -1),
            ]),
        ),
        case(
            "arctangent of tripled argument over quadratic with constant one ninth",
            Expr::mul([
                call("ArcTan", &scaled(&x, 3, 1)),
                power(&Expr::add([power(&x, 2), rational(1, 9)]), -1),
            ]),
        ),
        case(
            "arctangent of reflected argument over unit quadratic",
            Expr::mul([
                call("ArcTan", &scaled(&x, -1, 1)),
                power(&quadratic(&x, 1, 0, 1), -1),
            ]),
        ),
        case(
            "logarithm of unit quadratic",
            call("log", &quadratic(&x, 1, 0, 1)),
        ),
        case(
            "logarithm of shifted irreducible quadratic",
            call("log", &quadratic(&x, 1, 1, 1)),
        ),
        case(
            "logarithm of scaled irreducible quadratic",
            call("log", &quadratic(&x, 5, 3, 2)),
        ),
        case(
            "logarithm of irreducible quadratic with negative linear term",
            call("log", &quadratic(&x, 5, -4, 1)),
        ),
        case(
            "logarithm of split quadratic",
            call("log", &quadratic(&x, 2, -3, 1)),
        ),
        case(
            "logarithm of split quadratic with distinct roots",
            call("log", &quadratic(&x, 3, -4, 1)),
        ),
        case(
            "logarithm of split quadratic with irrational roots",
            call("log", &quadratic(&x, -2, 0, 1)),
        ),
        case(
            "logarithm of repeated-root quadratic",
            call("log", &quadratic(&x, 1, -2, 1)),
        ),
        case(
            "logarithm of scaled repeated-root quadratic",
            call("log", &quadratic(&x, 1, -4, 4)),
        ),
        case(
            "x times logarithm of unit quadratic",
            Expr::mul([x.clone(), call("log", &quadratic(&x, 1, 0, 1))]),
        ),
        case(
            "x squared times logarithm of unit quadratic",
            Expr::mul([power(&x, 2), call("log", &quadratic(&x, 1, 0, 1))]),
        ),
        case(
            "x cubed times logarithm of irreducible quadratic",
            Expr::mul([power(&x, 3), call("log", &quadratic(&x, 1, 1, 1))]),
        ),
        case(
            "x fourth power times logarithm of scaled irreducible quadratic",
            Expr::mul([power(&x, 4), call("log", &quadratic(&x, 5, 3, 2))]),
        ),
        case(
            "x times logarithm of split quadratic",
            Expr::mul([x.clone(), call("log", &quadratic(&x, 2, -3, 1))]),
        ),
        case(
            "x squared times logarithm of split quadratic",
            Expr::mul([power(&x, 2), call("log", &quadratic(&x, 3, -4, 1))]),
        ),
        case(
            "x cubed times logarithm of split quadratic with irrational roots",
            Expr::mul([power(&x, 3), call("log", &quadratic(&x, -2, 0, 1))]),
        ),
        case(
            "x squared times logarithm of repeated-root quadratic",
            Expr::mul([power(&x, 2), call("log", &quadratic(&x, 1, -2, 1))]),
        ),
        case(
            "x times logarithm of scaled repeated-root quadratic",
            Expr::mul([x.clone(), call("log", &quadratic(&x, 1, -4, 4))]),
        ),
        case(
            "logarithm over square",
            Expr::mul([call("log", &x), power(&x, -2)]),
        ),
        case(
            "squared logarithm over cube",
            Expr::mul([power(&call("log", &x), 2), power(&x, -3)]),
        ),
        case(
            "cubed logarithm over square",
            Expr::mul([power(&call("log", &x), 3), power(&x, -2)]),
        ),
        case(
            "fourth logarithm power over fifth power",
            Expr::mul([power(&call("log", &x), 4), power(&x, -5)]),
        ),
        case(
            "squared logarithm over fourth power",
            Expr::mul([power(&call("log", &x), 2), power(&x, -4)]),
        ),
        case(
            "logarithm over cube",
            Expr::mul([call("log", &x), power(&x, -3)]),
        ),
        case(
            "cubed logarithm over cube",
            Expr::mul([power(&call("log", &x), 3), power(&x, -3)]),
        ),
        case(
            "fourth logarithm power over square",
            Expr::mul([power(&call("log", &x), 4), power(&x, -2)]),
        ),
    ]
}

fn case(name: &str, expression: Expr) -> (String, Expr) {
    (name.to_string(), expression)
}

fn affine(x: &Expr, offset: i64, slope: i64) -> Expr {
    Expr::add([
        Expr::integer(offset),
        Expr::mul([Expr::integer(slope), x.clone()]),
    ])
}

fn quadratic(x: &Expr, constant: i64, linear: i64, square: i64) -> Expr {
    Expr::add([affine(x, constant, linear), scale(&power(x, 2), square)])
}

fn scaled(x: &Expr, numerator: i64, denominator: i64) -> Expr {
    Expr::mul([rational(numerator, denominator), x.clone()])
}

fn scale(expression: &Expr, factor: i64) -> Expr {
    Expr::mul([Expr::integer(factor), expression.clone()])
}

fn call(name: &str, argument: &Expr) -> Expr {
    Expr::apply(name, [argument.clone()])
}

fn power(base: &Expr, exponent: i64) -> Expr {
    Expr::pow(base.clone(), exponent).expect("valid fixture power")
}

fn rational(numerator: i64, denominator: i64) -> Expr {
    Expr::rational(numerator, denominator).expect("nonzero fixture denominator")
}
