use num_rational::BigRational;
use symrs_core::Expr;

mod circular;
mod composites;
mod generalized;
mod hyperbolic;
mod rubi;
pub(super) mod special;

type Case = (&'static str, Expr);

pub fn cases() -> Vec<(String, Expr)> {
    let x = Expr::symbol("x");
    let mut cases = Vec::new();
    cases.extend(basics(&x));
    cases.extend(algebraic(&x));
    cases.extend(exponential_and_logarithmic(&x));
    cases.extend(circular(&x));
    cases.extend(hyperbolic_and_inverse(&x));
    let mut cases: Vec<_> = cases
        .into_iter()
        .map(|(name, expr)| (name.into(), expr))
        .collect();
    cases.extend(special::cases());
    cases.extend(special::exponential_cases());
    cases.extend(generalized::cases());
    cases.extend(hyperbolic::cases());
    cases.extend(composites::cases());
    cases.extend(circular::cases());
    cases
}

pub use rubi::cases as rubi_cases;

fn basics(x: &Expr) -> impl IntoIterator<Item = Case> {
    [
        ("zero", integer(0)),
        ("rational constant", rational(7, 3)),
        ("variable", x.clone()),
        ("square monomial", power(x, 2)),
        ("seventh power monomial", power(x, 7)),
        ("reciprocal monomial", power(x, -1)),
        ("negative integral power", power(x, -3)),
        ("square root of x", rational_power(x, 1, 2)),
        ("cube root of x", rational_power(x, 1, 3)),
        ("reciprocal square of a cube root", rational_power(x, -2, 3)),
        ("x to the power minus five halves", rational_power(x, -5, 2)),
        (
            "rational multiple of a power",
            Expr::mul([rational(-7, 4), power(x, 4)]),
        ),
        (
            "polynomial with missing powers",
            Expr::add([
                power(x, 4),
                Expr::mul([integer(-2), x.clone()]),
                rational(3, 5),
            ]),
        ),
        (
            "Laurent polynomial",
            Expr::add([
                power(x, 3),
                power(x, -1),
                Expr::mul([integer(2), power(x, -2)]),
            ]),
        ),
        (
            "sum of different radicals",
            Expr::add([rational_power(x, 2, 5), rational_power(x, -1, 2)]),
        ),
        (
            "long sum across elementary rule families",
            Expr::add([
                rational(-1, 4),
                power(x, 6),
                Expr::mul([power(x, 2), call("exp", &affine(x, -1, 1))]),
                power(&call("log", &affine(x, 4, 1)), 2),
                rational_power(&quadratic(x, 2, 1, 1), 1, 2),
                Expr::mul([call("sin", x), call("cos", &affine(x, 1, -2))]),
                call("cosh", &affine(x, 1, 1)),
                call("ArcTan", x),
            ]),
        ),
    ]
}

fn algebraic(x: &Expr) -> impl IntoIterator<Item = Case> {
    let line = affine(x, 5, -2);
    let sum_of_squares = quadratic(x, 2, 2, 3);
    let difference_of_squares = quadratic(x, 3, -2, -1);
    let shifted_square = quadratic(x, 4, -4, 1);
    let exterior = quadratic(x, -1, 0, 4);
    let binomial = |constant, degree| Expr::add([integer(constant), power(x, degree)]);
    let cubic = binomial(4, 3);
    let quartic = binomial(1, 4);
    let numerator = quadratic(x, -2, 3, 4);
    let squared_parameter = power(&Expr::symbol("a"), 2);
    let parameterized_numerator =
        Expr::add([Expr::symbol("a"), Expr::mul([Expr::symbol("b"), x.clone()])]);
    let parameterized_binomial = Expr::add([
        Expr::symbol("a"),
        Expr::mul([Expr::symbol("b"), power(x, 3)]),
    ]);
    [
        ("affine reciprocal", power(&line, -1)),
        (
            "shifted affine to a positive integral power",
            power(&line, 5),
        ),
        ("reciprocal of an affine cube", power(&line, -3)),
        (
            "radical of an affine expression",
            rational_power(&line, 3, 2),
        ),
        (
            "inverse radical with negative slope",
            rational_power(&line, -1, 2),
        ),
        (
            "cube root and negative affine offset",
            rational_power(&affine(x, -5, 2), 1, 3),
        ),
        (
            "power times affine square from expansion",
            Expr::mul([power(x, 3), power(&line, 2)]),
        ),
        (
            "affine cube over x with logarithmic term",
            Expr::mul([power(x, -1), power(&line, 3)]),
        ),
        (
            "quadratic reciprocal with no real poles",
            power(&sum_of_squares, -1),
        ),
        (
            "quadratic reciprocal with two real poles",
            power(&difference_of_squares, -1),
        ),
        (
            "quadratic reciprocal with a repeated root",
            power(&shifted_square, -1),
        ),
        (
            "quadratic reciprocal squared reduction",
            power(&sum_of_squares, -2),
        ),
        (
            "quadratic reciprocal cubed reduction",
            power(&difference_of_squares, -3),
        ),
        ("repeated-root reciprocal power", power(&shifted_square, -3)),
        (
            "inverse root of a symbolic sum of squares",
            rational_power(&Expr::add([squared_parameter.clone(), power(x, 2)]), -1, 2),
        ),
        (
            "inverse root of a symbolic difference of squares",
            rational_power(
                &Expr::add([squared_parameter, Expr::mul([integer(-1), power(x, 2)])]),
                -1,
                2,
            ),
        ),
        (
            "inverse root of a strictly positive symbolic quadratic",
            rational_power(
                &Expr::add([integer(1), power(&Expr::symbol("a"), 2), power(x, 2)]),
                -1,
                2,
            ),
        ),
        (
            "reciprocal of a positive quadratic radical",
            rational_power(&sum_of_squares, -1, 2),
        ),
        (
            "reciprocal of a concave quadratic radical",
            rational_power(&difference_of_squares, -1, 2),
        ),
        (
            "reciprocal of an exterior quadratic radical",
            rational_power(&exterior, -1, 2),
        ),
        (
            "reciprocal of a squared linear radical",
            rational_power(&shifted_square, -1, 2),
        ),
        (
            "quadratic radical reduction",
            rational_power(&sum_of_squares, 1, 2),
        ),
        (
            "quadratic reciprocal radical power reduction",
            rational_power(&sum_of_squares, -3, 2),
        ),
        (
            "concave quadratic radical reduction",
            rational_power(&difference_of_squares, 1, 2),
        ),
        (
            "linear numerator over a quadratic",
            Expr::mul([affine(x, -1, 4), power(&sum_of_squares, -1)]),
        ),
        (
            "quadratic numerator over a quadratic square",
            Expr::mul([numerator.clone(), power(&sum_of_squares, -2)]),
        ),
        (
            "quadratic numerator over a negative quadratic cube",
            Expr::mul([numerator.clone(), power(&difference_of_squares, -3)]),
        ),
        (
            "quadratic numerator over a quadratic radical",
            Expr::mul([numerator.clone(), rational_power(&sum_of_squares, -1, 2)]),
        ),
        (
            "quadratic numerator times a quadratic radical",
            Expr::mul([numerator, rational_power(&sum_of_squares, 1, 2)]),
        ),
        (
            "polynomial substitution into a cubic reciprocal",
            Expr::mul([power(x, 2), power(&cubic, -1)]),
        ),
        (
            "polynomial substitution into a quartic radical",
            Expr::mul([power(x, 3), rational_power(&quartic, 1, 2)]),
        ),
        (
            "polynomial substitution into a reciprocal quartic radical",
            Expr::mul([power(x, 3), rational_power(&quartic, -1, 2)]),
        ),
        (
            "binomial expansion with a negative monomial power",
            Expr::mul([power(x, -4), power(&cubic, 2)]),
        ),
        (
            "binomial reciprocal squared with a simple pole at x",
            Expr::mul([power(x, -1), power(&cubic, -2)]),
        ),
        (
            "binomial reciprocal squared with a fourth-order pole at x",
            Expr::mul([power(x, -4), power(&cubic, -2)]),
        ),
        (
            "binomial substitution with two polynomial terms",
            Expr::mul([power(x, 5), rational_power(&cubic, 2, 3)]),
        ),
        (
            "binomial substitution with three polynomial terms",
            Expr::mul([power(x, 8), rational_power(&cubic, -1, 3)]),
        ),
        (
            "symbolic coefficients in a quadratic numerator",
            Expr::mul([
                parameterized_numerator,
                rational_power(&sum_of_squares, -1, 2),
            ]),
        ),
        (
            "symbolic binomial coefficients in polynomial substitution",
            Expr::mul([power(x, 2), rational_power(&parameterized_binomial, -1, 3)]),
        ),
        (
            "rational partial fractions with three simple poles",
            power(
                &Expr::add([power(x, 3), Expr::mul([integer(-1), x.clone()])]),
                -1,
            ),
        ),
        (
            "rational partial fractions over two positive quadratics",
            power(
                &Expr::add([
                    power(x, 4),
                    Expr::mul([integer(5), power(x, 2)]),
                    integer(4),
                ]),
                -1,
            ),
        ),
        (
            "rational partial fractions over conjugate quadratics",
            Expr::mul([
                Expr::add([power(x, 2), integer(3)]),
                power(
                    &Expr::add([
                        power(x, 4),
                        Expr::mul([integer(-2), power(x, 2)]),
                        integer(9),
                    ]),
                    -1,
                ),
            ]),
        ),
        (
            "cubic binomial reciprocal with mixed roots",
            power(&binomial(1, 3), -1),
        ),
    ]
}

fn exponential_and_logarithmic(x: &Expr) -> impl IntoIterator<Item = Case> {
    let u = affine(x, -1, 2);
    let v = affine(x, 3, -1);
    let exp = call("exp", x);
    let exp_affine = call("exp", &u);
    let log = call("log", x);
    let log_affine = call("log", &affine(x, 5, 1));
    [
        ("exponential", exp.clone()),
        ("exponential of an affine argument", exp_affine.clone()),
        ("x times exponential", Expr::mul([x.clone(), exp])),
        (
            "polynomial exponential reduction",
            Expr::mul([power(x, 4), exp_affine.clone()]),
        ),
        (
            "exponential times sine",
            Expr::mul([exp_affine.clone(), call("sin", &v)]),
        ),
        (
            "exponential times cosine",
            Expr::mul([exp_affine, call("cos", &v)]),
        ),
        ("natural logarithm", log.clone()),
        ("logarithm of an affine argument", log_affine.clone()),
        (
            "x squared times logarithm",
            Expr::mul([power(x, 2), log.clone()]),
        ),
        ("square of logarithm reduction", power(&log_affine, 2)),
        (
            "x times logarithm squared reduction",
            Expr::mul([x.clone(), power(&log, 2)]),
        ),
        (
            "monomial times an affine logarithm",
            Expr::mul([power(x, 3), log_affine.clone()]),
        ),
        ("logarithm over x", Expr::mul([power(x, -1), log.clone()])),
        (
            "logarithm cubed over x",
            Expr::mul([power(x, -1), power(&log, 3)]),
        ),
        (
            "reciprocal of x and logarithm",
            Expr::mul([power(x, -1), power(&log, -1)]),
        ),
        (
            "reciprocal of x and logarithm cubed",
            Expr::mul([power(x, -1), power(&log, -3)]),
        ),
        (
            "grouped denominator of x and log squared",
            power(&Expr::mul([x.clone(), power(&log, 2)]), -1),
        ),
        (
            "linearity across a logarithm and exponential",
            Expr::add([log_affine, call("exp", &v), power(x, 2)]),
        ),
    ]
}

fn circular(x: &Expr) -> impl IntoIterator<Item = Case> {
    let u = affine(x, 1, 2);
    let v = affine(x, -3, 1);
    let w = affine(x, 2, -3);
    let sin = call("sin", &u);
    let cos = call("cos", &u);
    let tan = call("tan", &u);
    let cot = call("cot", &u);
    let sec = call("sec", &u);
    let csc = call("csc", &u);
    [
        ("affine sine", sin.clone()),
        ("affine cosine", cos.clone()),
        ("affine tangent", tan.clone()),
        ("affine cotangent", cot.clone()),
        ("affine secant", sec.clone()),
        ("affine cosecant", csc.clone()),
        ("sine squared", power(&sin, 2)),
        ("sine odd power reduction", power(&sin, 5)),
        ("cosine squared", power(&cos, 2)),
        ("cosine even power reduction", power(&cos, 6)),
        ("tangent squared reduction", power(&tan, 2)),
        ("tangent odd power reduction", power(&tan, 5)),
        ("cotangent squared reduction", power(&cot, 2)),
        ("cotangent odd power reduction", power(&cot, 3)),
        ("secant squared substitution", power(&sec, 2)),
        ("secant cubed reduction", power(&sec, 3)),
        ("secant even power reduction", power(&sec, 4)),
        ("cosecant squared substitution", power(&csc, 2)),
        ("cosecant cubed reduction", power(&csc, 3)),
        ("reciprocal of sine squared", power(&sin, -2)),
        ("reciprocal of cosine cubed", power(&cos, -3)),
        ("reciprocal of tangent cubed", power(&tan, -3)),
        ("reciprocal of secant squared", power(&sec, -2)),
        ("reciprocal of cotangent", power(&cot, -1)),
        ("reciprocal of cosecant cubed", power(&csc, -3)),
        ("sine times cosine", Expr::mul([sin.clone(), cos.clone()])),
        (
            "odd sine power times even cosine power",
            Expr::mul([power(&sin, 3), power(&cos, 2)]),
        ),
        (
            "even sine power times odd cosine power",
            Expr::mul([power(&sin, 2), power(&cos, 3)]),
        ),
        (
            "both-even sine and cosine powers",
            Expr::mul([power(&sin, 2), power(&cos, 4)]),
        ),
        (
            "tangent times secant",
            Expr::mul([tan.clone(), sec.clone()]),
        ),
        (
            "even tangent power times even secant power",
            Expr::mul([power(&tan, 2), power(&sec, 4)]),
        ),
        (
            "odd tangent power times odd secant power",
            Expr::mul([power(&tan, 3), power(&sec, 3)]),
        ),
        (
            "even tangent power times odd secant power",
            Expr::mul([power(&tan, 2), power(&sec, 3)]),
        ),
        (
            "cotangent times cosecant",
            Expr::mul([cot.clone(), csc.clone()]),
        ),
        (
            "cotangent and cosecant power reduction",
            Expr::mul([power(&cot, 4), power(&csc, 3)]),
        ),
        (
            "product of sines with different slopes",
            Expr::mul([sin.clone(), call("sin", &v)]),
        ),
        (
            "product of sine and cosine with different slopes",
            Expr::mul([sin, call("cos", &w)]),
        ),
        (
            "product of cosines with different slopes",
            Expr::mul([cos.clone(), call("cos", &v)]),
        ),
        (
            "product of cosines with the same slope but different offsets",
            Expr::mul([cos, call("cos", &affine(x, -1, 2))]),
        ),
    ]
}

fn hyperbolic_and_inverse(x: &Expr) -> impl IntoIterator<Item = Case> {
    let u = affine(x, 1, -2);
    let small = Expr::add([rational(1, 4), Expr::mul([rational(1, 8), x.clone()])]);
    [
        ("hyperbolic sine", call("sinh", x)),
        ("affine hyperbolic sine", call("sinh", &u)),
        ("affine hyperbolic cosine", call("cosh", &u)),
        ("affine hyperbolic tangent", call("tanh", &u)),
        (
            "square of affine hyperbolic secant",
            power(&call("sech", &u), 2),
        ),
        ("inverse circular tangent", call("ArcTan", x)),
        (
            "inverse circular tangent of affine argument",
            call("ArcTan", &u),
        ),
        (
            "inverse circular sine of affine argument",
            call("ArcSin", &small),
        ),
        (
            "inverse circular cosine of affine argument",
            call("ArcCos", &small),
        ),
        ("inverse hyperbolic sine", call("ArcSinh", x)),
        (
            "inverse hyperbolic sine of affine argument",
            call("ArcSinh", &u),
        ),
        (
            "inverse hyperbolic tangent of affine argument",
            call("ArcTanh", &small),
        ),
    ]
}

fn affine(x: &Expr, offset: i64, slope: i64) -> Expr {
    Expr::add([integer(offset), Expr::mul([integer(slope), x.clone()])])
}

fn quadratic(x: &Expr, constant: i64, linear: i64, square: i64) -> Expr {
    Expr::add([
        affine(x, constant, linear),
        Expr::mul([integer(square), power(x, 2)]),
    ])
}

fn call(name: &str, argument: &Expr) -> Expr {
    Expr::apply(name, [argument.clone()])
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
