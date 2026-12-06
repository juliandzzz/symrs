use symrs_core::Expr;

type Case = (String, Expr);

pub(super) fn cases() -> Vec<Case> {
    let x = Expr::symbol("x");
    let mut cases = Vec::new();
    cases.extend(monomial_products(&x));
    cases.extend(sine_cosine_powers(&x));
    cases.extend(sine_cosine_mixed_products(&x));
    cases.extend(tangent_powers(&x));
    cases.extend(tangent_secant_products(&x));
    cases.extend(secant_powers(&x));
    cases.extend(cotangent_cosecant_powers(&x));
    cases.extend(cotangent_cosecant_products(&x));
    cases.extend(reciprocal_affine_hyperbolics(&x));
    cases.extend(reciprocal_squared_affine_hyperbolics(&x));
    cases.extend(reciprocal_products(&x));
    cases.extend(reciprocal_powers(&x));
    for (head, a, b, exponent) in [
        ("cosh", -3, -2, -1),
        ("cosh", 1, -2, -1),
        ("cosh", -2, 1, -1),
        ("cosh", -2, 2, -1),
        ("cosh", 2, -2, -1),
        ("cosh", -3, 2, -2),
        ("sinh", -2, 1, -1),
        ("sinh", 2, -1, -2),
    ] {
        let denominator = Expr::add([
            Expr::integer(a),
            Expr::mul([Expr::integer(b), call(head, &x)]),
        ]);
        cases.push((
            format!("signed hyperbolic reciprocal {head} {a},{b};{exponent}"),
            power(&denominator, exponent),
        ));
    }
    cases
}

fn monomial_products(x: &Expr) -> Vec<Case> {
    let sinh = call("sinh", x);
    let cosh = call("cosh", x);
    vec![
        case(
            "hyperbolic x times sinh x",
            Expr::mul([x.clone(), sinh.clone()]),
        ),
        case(
            "hyperbolic x squared times cosh x",
            Expr::mul([power(x, 2), cosh.clone()]),
        ),
        case(
            "hyperbolic x cubed times sinh of two x minus one",
            Expr::mul([power(x, 3), call("sinh", &affine(x, -1, 2))]),
        ),
        case(
            "hyperbolic x squared times cosh of two x plus three",
            Expr::mul([power(x, 2), call("cosh", &affine(x, 3, 2))]),
        ),
        case(
            "hyperbolic x fourth times cosh of three x",
            Expr::mul([power(x, 4), call("cosh", &affine(x, 0, 3))]),
        ),
        case(
            "hyperbolic x fifth times sinh x",
            Expr::mul([power(x, 5), sinh]),
        ),
        case(
            "hyperbolic x times cosh of one minus two x",
            Expr::mul([x.clone(), call("cosh", &affine(x, 1, -2))]),
        ),
        case(
            "hyperbolic x sixth times sinh of two x",
            Expr::mul([power(x, 6), call("sinh", &affine(x, 0, 2))]),
        ),
        case(
            "hyperbolic x squared times cosh of one minus x",
            Expr::mul([power(x, 2), call("cosh", &affine(x, 1, -1))]),
        ),
    ]
}

fn sine_cosine_powers(x: &Expr) -> Vec<Case> {
    vec![
        case("hyperbolic sinh squared x", power(&call("sinh", x), 2)),
        case(
            "hyperbolic sinh cubed of two x plus one",
            power(&call("sinh", &affine(x, 1, 2)), 3),
        ),
        case("hyperbolic sinh fourth x", power(&call("sinh", x), 4)),
        case(
            "hyperbolic sinh fifth of three x minus two",
            power(&call("sinh", &affine(x, -2, 3)), 5),
        ),
        case(
            "hyperbolic cosh squared of two x minus one",
            power(&call("cosh", &affine(x, -1, 2)), 2),
        ),
        case("hyperbolic cosh cubed x", power(&call("cosh", x), 3)),
        case(
            "hyperbolic cosh fourth of three x plus one",
            power(&call("cosh", &affine(x, 1, 3)), 4),
        ),
        case("hyperbolic cosh fifth x", power(&call("cosh", x), 5)),
    ]
}

fn sine_cosine_mixed_products(x: &Expr) -> Vec<Case> {
    let sinh = call("sinh", x);
    let cosh = call("cosh", x);
    vec![
        case(
            "hyperbolic sinh times cosh",
            Expr::mul([sinh.clone(), cosh.clone()]),
        ),
        case(
            "hyperbolic sinh squared times cosh",
            Expr::mul([power(&sinh, 2), cosh.clone()]),
        ),
        case(
            "hyperbolic sinh cubed times cosh squared",
            Expr::mul([power(&sinh, 3), power(&cosh, 2)]),
        ),
        case(
            "hyperbolic sinh fourth times cosh",
            Expr::mul([power(&sinh, 4), cosh]),
        ),
        case(
            "hyperbolic sinh times cosh fourth",
            Expr::mul([sinh.clone(), power(&call("cosh", x), 4)]),
        ),
        case(
            "hyperbolic sinh squared of two x plus one times cosh cubed of two x plus one",
            Expr::mul([
                power(&call("sinh", &affine(x, 1, 2)), 2),
                power(&call("cosh", &affine(x, 1, 2)), 3),
            ]),
        ),
        case(
            "hyperbolic reciprocal sinh times reciprocal cosh",
            Expr::mul([power(&sinh, -1), power(&call("cosh", x), -1)]),
        ),
    ]
}

fn tangent_powers(x: &Expr) -> Vec<Case> {
    vec![
        case("hyperbolic tanh squared x", power(&call("tanh", x), 2)),
        case(
            "hyperbolic tanh cubed of two x minus one",
            power(&call("tanh", &affine(x, -1, 2)), 3),
        ),
        case("hyperbolic tanh fourth x", power(&call("tanh", x), 4)),
        case(
            "hyperbolic tanh fifth of three x plus two",
            power(&call("tanh", &affine(x, 2, 3)), 5),
        ),
        case("hyperbolic tanh sixth x", power(&call("tanh", x), 6)),
    ]
}

fn tangent_secant_products(x: &Expr) -> Vec<Case> {
    let tanh = call("tanh", x);
    let sech = call("sech", x);
    vec![
        case(
            "hyperbolic tanh times sech",
            Expr::mul([tanh.clone(), sech.clone()]),
        ),
        case(
            "hyperbolic tanh squared times sech",
            Expr::mul([power(&tanh, 2), sech.clone()]),
        ),
        case(
            "hyperbolic tanh cubed times sech squared",
            Expr::mul([power(&tanh, 3), power(&sech, 2)]),
        ),
        case(
            "hyperbolic tanh fifth times sech cubed",
            Expr::mul([power(&tanh, 5), power(&sech, 3)]),
        ),
        case(
            "hyperbolic tanh fourth times sech squared",
            Expr::mul([power(&tanh, 4), power(&sech, 2)]),
        ),
        case(
            "hyperbolic tanh squared of two x plus one times sech fourth of two x plus one",
            Expr::mul([
                power(&call("tanh", &affine(x, 1, 2)), 2),
                power(&call("sech", &affine(x, 1, 2)), 4),
            ]),
        ),
        case(
            "hyperbolic tanh cubed times reciprocal sech",
            Expr::mul([power(&tanh, 3), power(&sech, -1)]),
        ),
    ]
}

fn secant_powers(x: &Expr) -> Vec<Case> {
    vec![
        case("hyperbolic sech x", call("sech", x)),
        case("hyperbolic sech cubed x", power(&call("sech", x), 3)),
        case(
            "hyperbolic sech fourth of two x minus one",
            power(&call("sech", &affine(x, -1, 2)), 4),
        ),
        case("hyperbolic sech fifth x", power(&call("sech", x), 5)),
    ]
}

fn cotangent_cosecant_powers(x: &Expr) -> Vec<Case> {
    vec![
        case("hyperbolic coth x", call("coth", x)),
        case("hyperbolic coth squared x", power(&call("coth", x), 2)),
        case(
            "hyperbolic coth cubed of two x plus one",
            power(&call("coth", &affine(x, 1, 2)), 3),
        ),
        case("hyperbolic coth fourth x", power(&call("coth", x), 4)),
        case("hyperbolic csch x", call("csch", x)),
        case("hyperbolic csch squared x", power(&call("csch", x), 2)),
        case(
            "hyperbolic csch cubed of two x minus one",
            power(&call("csch", &affine(x, -1, 2)), 3),
        ),
        case("hyperbolic csch fourth x", power(&call("csch", x), 4)),
    ]
}

fn cotangent_cosecant_products(x: &Expr) -> Vec<Case> {
    let coth = call("coth", x);
    let csch = call("csch", x);
    vec![
        case(
            "hyperbolic coth times csch",
            Expr::mul([coth.clone(), csch.clone()]),
        ),
        case(
            "hyperbolic coth squared times csch",
            Expr::mul([power(&coth, 2), csch.clone()]),
        ),
        case(
            "hyperbolic coth cubed times csch squared",
            Expr::mul([power(&coth, 3), power(&csch, 2)]),
        ),
        case(
            "hyperbolic coth fourth times csch cubed",
            Expr::mul([power(&coth, 4), power(&csch, 3)]),
        ),
        case(
            "hyperbolic coth squared of two x plus one times csch squared of two x plus one",
            Expr::mul([
                power(&call("coth", &affine(x, 1, 2)), 2),
                power(&call("csch", &affine(x, 1, 2)), 2),
            ]),
        ),
    ]
}

fn reciprocal_affine_hyperbolics(x: &Expr) -> Vec<Case> {
    vec![
        case(
            "hyperbolic reciprocal two plus cosh x",
            power(&Expr::add([Expr::integer(2), call("cosh", x)]), -1),
        ),
        case(
            "hyperbolic reciprocal one plus two cosh x",
            power(
                &Expr::add([
                    Expr::integer(1),
                    Expr::mul([Expr::integer(2), call("cosh", x)]),
                ]),
                -1,
            ),
        ),
        case(
            "hyperbolic reciprocal three plus two cosh of two x minus one",
            power(
                &Expr::add([
                    Expr::integer(3),
                    Expr::mul([Expr::integer(2), call("cosh", &affine(x, -1, 2))]),
                ]),
                -1,
            ),
        ),
        case(
            "hyperbolic reciprocal two plus two cosh x",
            power(
                &Expr::add([
                    Expr::integer(2),
                    Expr::mul([Expr::integer(2), call("cosh", x)]),
                ]),
                -1,
            ),
        ),
        case(
            "hyperbolic reciprocal two plus sinh x",
            power(&Expr::add([Expr::integer(2), call("sinh", x)]), -1),
        ),
        case(
            "hyperbolic reciprocal one plus two sinh x",
            power(
                &Expr::add([
                    Expr::integer(1),
                    Expr::mul([Expr::integer(2), call("sinh", x)]),
                ]),
                -1,
            ),
        ),
        case(
            "hyperbolic reciprocal three plus two sinh of two x plus one",
            power(
                &Expr::add([
                    Expr::integer(3),
                    Expr::mul([Expr::integer(2), call("sinh", &affine(x, 1, 2))]),
                ]),
                -1,
            ),
        ),
        case(
            "hyperbolic reciprocal four plus three sinh x",
            power(
                &Expr::add([
                    Expr::integer(4),
                    Expr::mul([Expr::integer(3), call("sinh", x)]),
                ]),
                -1,
            ),
        ),
    ]
}

fn reciprocal_squared_affine_hyperbolics(x: &Expr) -> Vec<Case> {
    vec![
        case(
            "hyperbolic reciprocal squared two plus cosh x",
            power(&Expr::add([Expr::integer(2), call("cosh", x)]), -2),
        ),
        case(
            "hyperbolic reciprocal squared one plus two cosh x",
            power(
                &Expr::add([
                    Expr::integer(1),
                    Expr::mul([Expr::integer(2), call("cosh", x)]),
                ]),
                -2,
            ),
        ),
        case(
            "hyperbolic reciprocal squared two plus sinh x",
            power(&Expr::add([Expr::integer(2), call("sinh", x)]), -2),
        ),
        case(
            "hyperbolic reciprocal squared three plus two sinh of two x minus one",
            power(
                &Expr::add([
                    Expr::integer(3),
                    Expr::mul([Expr::integer(2), call("sinh", &affine(x, -1, 2))]),
                ]),
                -2,
            ),
        ),
    ]
}

fn reciprocal_products(x: &Expr) -> Vec<Case> {
    vec![
        case(
            "hyperbolic reciprocal sinh times cosh",
            power(&Expr::mul([call("sinh", x), call("cosh", x)]), -1),
        ),
        case(
            "hyperbolic reciprocal sinh of two x plus one times cosh of two x plus one",
            power(
                &Expr::mul([
                    call("sinh", &affine(x, 1, 2)),
                    call("cosh", &affine(x, 1, 2)),
                ]),
                -1,
            ),
        ),
    ]
}

fn reciprocal_powers(x: &Expr) -> Vec<Case> {
    vec![
        case(
            "hyperbolic reciprocal sinh cubed x",
            power(&call("sinh", x), -3),
        ),
        case(
            "hyperbolic reciprocal cosh squared of two x plus one",
            power(&call("cosh", &affine(x, 1, 2)), -2),
        ),
        case("hyperbolic reciprocal tanh x", power(&call("tanh", x), -1)),
        case("hyperbolic reciprocal coth x", power(&call("coth", x), -1)),
        case(
            "hyperbolic reciprocal sech squared x",
            power(&call("sech", x), -2),
        ),
        case("hyperbolic reciprocal csch x", power(&call("csch", x), -1)),
        case(
            "hyperbolic tanh times reciprocal sech",
            Expr::mul([call("tanh", x), power(&call("sech", x), -1)]),
        ),
    ]
}

fn case(name: &str, expression: Expr) -> Case {
    (name.to_owned(), expression)
}

fn call(name: &str, argument: &Expr) -> Expr {
    Expr::apply(name, [argument.clone()])
}

fn power(base: &Expr, exponent: i64) -> Expr {
    Expr::pow(base.clone(), exponent).expect("valid corpus power")
}

fn affine(x: &Expr, offset: i64, slope: i64) -> Expr {
    Expr::add([
        Expr::integer(offset),
        Expr::mul([Expr::integer(slope), x.clone()]),
    ])
}
