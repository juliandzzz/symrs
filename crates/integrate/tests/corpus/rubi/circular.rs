use symrs_core::Expr;

pub(super) fn cases() -> Vec<(String, Expr)> {
    let x = Expr::symbol("x");
    let mut cases = Vec::new();
    circular_power_products(&x, &mut cases);
    sine_powers(&x, &mut cases);
    cosine_powers(&x, &mut cases);
    tangent_secant_squares(&x, &mut cases);
    cotangent_cosecant_squares(&x, &mut cases);
    secant_squares(&x, &mut cases);
    cosecant_squares(&x, &mut cases);
    tangent_even_powers(&x, &mut cases);
    cotangent_even_powers(&x, &mut cases);
    secant_even_powers(&x, &mut cases);
    cosecant_even_powers(&x, &mut cases);
    secant_tangent_products(&x, &mut cases);
    cosecant_cotangent_products(&x, &mut cases);
    hyperbolic_power_products(&x, &mut cases);
    sinh_powers(&x, &mut cases);
    cosh_powers(&x, &mut cases);
    tanh_sech_squares(&x, &mut cases);
    coth_csch_squares(&x, &mut cases);
    sech_squares(&x, &mut cases);
    csch_squares(&x, &mut cases);
    tanh_even_powers(&x, &mut cases);
    coth_even_powers(&x, &mut cases);
    sech_even_powers(&x, &mut cases);
    csch_even_powers(&x, &mut cases);
    sech_tanh_products(&x, &mut cases);
    csch_coth_products(&x, &mut cases);
    cases
}

const POLYNOMIALS: [(i64, i64); 7] = [(2, 3), (1, -2), (3, 1), (4, -3), (-1, 2), (5, 2), (-2, -1)];

const ARGUMENTS: [(i64, i64); 7] = [(1, -2), (-2, 3), (3, 1), (0, 2), (-1, -1), (2, 3), (-3, 2)];

fn circular_power_products(x: &Expr, cases: &mut Vec<(String, Expr)>) {
    let shapes = [
        (1, 1, 1),
        (1, 1, 2),
        (1, 2, 1),
        (1, 2, 2),
        (1, 2, 3),
        (1, 3, 2),
        (2, 1, 1),
        (2, 1, 2),
        (2, 2, 1),
        (2, 2, 2),
        (2, 3, 1),
        (1, 1, 3),
    ];
    for (index, (m, n, p)) in shapes.into_iter().enumerate() {
        let (constant, slope) = POLYNOMIALS[index % POLYNOMIALS.len()];
        let (offset, rate) = ARGUMENTS[(index + 1) % ARGUMENTS.len()];
        let argument = affine(x, offset, rate);
        let integrand = Expr::mul([
            power(&affine(x, constant, slope), m),
            power(&call("sin", &argument), n),
            power(&call("cos", &argument), p),
        ]);
        cases.push((
            format!("rubi-4 curated polynomial sine cosine powers {index}"),
            integrand,
        ));
    }
}

fn sine_powers(x: &Expr, cases: &mut Vec<(String, Expr)>) {
    let shapes = [
        (1, 1),
        (1, 2),
        (1, 3),
        (1, 4),
        (1, 5),
        (2, 1),
        (2, 2),
        (2, 3),
        (2, 4),
        (3, 1),
        (3, 2),
        (3, 3),
    ];
    for (index, (m, n)) in shapes.into_iter().enumerate() {
        let (constant, slope) = POLYNOMIALS[(index + 2) % POLYNOMIALS.len()];
        let (offset, rate) = ARGUMENTS[index % ARGUMENTS.len()];
        let argument = affine(x, offset, rate);
        let integrand = Expr::mul([
            power(&affine(x, constant, slope), m),
            power(&call("sin", &argument), n),
        ]);
        cases.push((
            format!("rubi-4 curated polynomial sine power {index}"),
            integrand,
        ));
    }
}

fn cosine_powers(x: &Expr, cases: &mut Vec<(String, Expr)>) {
    let shapes = [
        (1, 1),
        (1, 2),
        (1, 3),
        (1, 4),
        (2, 1),
        (2, 2),
        (2, 3),
        (3, 1),
        (3, 2),
        (2, 4),
        (2, 3),
        (4, 2),
    ];
    for (index, (m, n)) in shapes.into_iter().enumerate() {
        let (constant, slope) = POLYNOMIALS[(index + 3) % POLYNOMIALS.len()];
        let (offset, rate) = ARGUMENTS[(index + 2) % ARGUMENTS.len()];
        let argument = affine(x, offset, rate);
        let integrand = Expr::mul([
            power(&affine(x, constant, slope), m),
            power(&call("cos", &argument), n),
        ]);
        cases.push((
            format!("rubi-4 curated polynomial cosine power {index}"),
            integrand,
        ));
    }
}

fn tangent_secant_squares(x: &Expr, cases: &mut Vec<(String, Expr)>) {
    for (index, (m, n)) in [(1, 1), (1, 2), (1, 3), (1, 4), (2, 1), (2, 3), (1, 5)]
        .into_iter()
        .enumerate()
    {
        let (constant, slope) = POLYNOMIALS[(index + 1) % POLYNOMIALS.len()];
        let (offset, rate) = ARGUMENTS[(index + 3) % ARGUMENTS.len()];
        let argument = affine(x, offset, rate);
        let integrand = Expr::mul([
            power(&affine(x, constant, slope), m),
            power(&call("tan", &argument), n),
            power(&call("sec", &argument), 2),
        ]);
        cases.push((
            format!("rubi-4 curated polynomial tangent secant squared {index}"),
            integrand,
        ));
    }
}

fn cotangent_cosecant_squares(x: &Expr, cases: &mut Vec<(String, Expr)>) {
    for (index, (m, n)) in [(1, 1), (1, 2), (1, 3), (1, 4), (2, 1), (2, 3), (2, 5)]
        .into_iter()
        .enumerate()
    {
        let (constant, slope) = POLYNOMIALS[(index + 4) % POLYNOMIALS.len()];
        let (offset, rate) = ARGUMENTS[(index + 5) % ARGUMENTS.len()];
        let argument = affine(x, offset, rate);
        let integrand = Expr::mul([
            power(&affine(x, constant, slope), m),
            power(&call("cot", &argument), n),
            power(&call("csc", &argument), 2),
        ]);
        cases.push((
            format!("rubi-4 curated polynomial cotangent cosecant squared {index}"),
            integrand,
        ));
    }
}

fn secant_squares(x: &Expr, cases: &mut Vec<(String, Expr)>) {
    for index in 0..3 {
        let (constant, slope) = POLYNOMIALS[(index + 5) % POLYNOMIALS.len()];
        let (offset, rate) = ARGUMENTS[(index + 4) % ARGUMENTS.len()];
        let argument = affine(x, offset, rate);
        let integrand = Expr::mul([
            affine(x, constant, slope),
            power(&call("sec", &argument), 2),
        ]);
        cases.push((
            format!("rubi-4 curated polynomial secant squared {index}"),
            integrand,
        ));
    }
}

fn cosecant_squares(x: &Expr, cases: &mut Vec<(String, Expr)>) {
    for index in 0..3 {
        let (constant, slope) = POLYNOMIALS[(index + 6) % POLYNOMIALS.len()];
        let (offset, rate) = ARGUMENTS[(index + 6) % ARGUMENTS.len()];
        let argument = affine(x, offset, rate);
        let integrand = Expr::mul([
            affine(x, constant, slope),
            power(&call("csc", &argument), 2),
        ]);
        cases.push((
            format!("rubi-4 curated polynomial cosecant squared {index}"),
            integrand,
        ));
    }
}

fn tangent_even_powers(x: &Expr, cases: &mut Vec<(String, Expr)>) {
    for (index, n) in [2, 4, 6, 4].into_iter().enumerate() {
        let (constant, slope) = POLYNOMIALS[index % POLYNOMIALS.len()];
        let (offset, rate) = ARGUMENTS[(index + 2) % ARGUMENTS.len()];
        let integrand = Expr::mul([
            affine(x, constant, slope),
            power(&call("tan", &affine(x, offset, rate)), n),
        ]);
        cases.push((
            format!("rubi-4 curated linear tangent even power {index}"),
            integrand,
        ));
    }
}

fn cotangent_even_powers(x: &Expr, cases: &mut Vec<(String, Expr)>) {
    for (index, n) in [2, 4, 6].into_iter().enumerate() {
        let (constant, slope) = POLYNOMIALS[(index + 1) % POLYNOMIALS.len()];
        let (offset, rate) = ARGUMENTS[(index + 3) % ARGUMENTS.len()];
        let integrand = Expr::mul([
            affine(x, constant, slope),
            power(&call("cot", &affine(x, offset, rate)), n),
        ]);
        cases.push((
            format!("rubi-4 curated linear cotangent even power {index}"),
            integrand,
        ));
    }
}

fn secant_even_powers(x: &Expr, cases: &mut Vec<(String, Expr)>) {
    for (index, n) in [2, 4, 2].into_iter().enumerate() {
        let (constant, slope) = POLYNOMIALS[(index + 2) % POLYNOMIALS.len()];
        let (offset, rate) = ARGUMENTS[(index + 4) % ARGUMENTS.len()];
        let integrand = Expr::mul([
            affine(x, constant, slope),
            power(&call("sec", &affine(x, offset, rate)), n),
        ]);
        cases.push((
            format!("rubi-4 curated linear secant even power {index}"),
            integrand,
        ));
    }
}

fn cosecant_even_powers(x: &Expr, cases: &mut Vec<(String, Expr)>) {
    for (index, n) in [2, 4, 6].into_iter().enumerate() {
        let (constant, slope) = POLYNOMIALS[(index + 3) % POLYNOMIALS.len()];
        let (offset, rate) = ARGUMENTS[(index + 5) % ARGUMENTS.len()];
        let integrand = Expr::mul([
            affine(x, constant, slope),
            power(&call("csc", &affine(x, offset, rate)), n),
        ]);
        cases.push((
            format!("rubi-4 curated linear cosecant even power {index}"),
            integrand,
        ));
    }
}

fn secant_tangent_products(x: &Expr, cases: &mut Vec<(String, Expr)>) {
    for (index, n) in [1, 2, 3, 4, 5].into_iter().enumerate() {
        let (constant, slope) = POLYNOMIALS[(index + 4) % POLYNOMIALS.len()];
        let (offset, rate) = ARGUMENTS[(index + 1) % ARGUMENTS.len()];
        let argument = affine(x, offset, rate);
        let integrand = Expr::mul([
            affine(x, constant, slope),
            power(&call("sec", &argument), n),
            call("tan", &argument),
        ]);
        cases.push((
            format!("rubi-4 curated linear secant tangent {index}"),
            integrand,
        ));
    }
}

fn cosecant_cotangent_products(x: &Expr, cases: &mut Vec<(String, Expr)>) {
    for (index, n) in [1, 2, 3, 4, 5].into_iter().enumerate() {
        let (constant, slope) = POLYNOMIALS[(index + 5) % POLYNOMIALS.len()];
        let (offset, rate) = ARGUMENTS[(index + 3) % ARGUMENTS.len()];
        let argument = affine(x, offset, rate);
        let integrand = Expr::mul([
            affine(x, constant, slope),
            power(&call("csc", &argument), n),
            call("cot", &argument),
        ]);
        cases.push((
            format!("rubi-4 curated linear cosecant cotangent {index}"),
            integrand,
        ));
    }
}

fn hyperbolic_power_products(x: &Expr, cases: &mut Vec<(String, Expr)>) {
    let shapes = [
        (1, 1, 1),
        (1, 1, 2),
        (1, 2, 1),
        (1, 2, 2),
        (1, 2, 3),
        (1, 1, 3),
        (2, 1, 1),
        (2, 1, 2),
        (2, 2, 1),
        (2, 2, 2),
        (2, 3, 1),
        (2, 2, 2),
    ];
    for (index, (m, n, p)) in shapes.into_iter().enumerate() {
        let (constant, slope) = POLYNOMIALS[(index + 3) % POLYNOMIALS.len()];
        let (offset, rate) = ARGUMENTS[(index + 4) % ARGUMENTS.len()];
        let argument = affine(x, offset, rate);
        let integrand = Expr::mul([
            power(&affine(x, constant, slope), m),
            power(&call("sinh", &argument), n),
            power(&call("cosh", &argument), p),
        ]);
        cases.push((
            format!("rubi-6 curated polynomial sinh cosh powers {index}"),
            integrand,
        ));
    }
}

fn sinh_powers(x: &Expr, cases: &mut Vec<(String, Expr)>) {
    let shapes = [
        (1, 1),
        (1, 2),
        (1, 3),
        (1, 4),
        (2, 1),
        (2, 2),
        (2, 3),
        (3, 1),
        (3, 2),
        (4, 1),
    ];
    for (index, (m, n)) in shapes.into_iter().enumerate() {
        let (constant, slope) = POLYNOMIALS[(index + 4) % POLYNOMIALS.len()];
        let (offset, rate) = ARGUMENTS[(index + 1) % ARGUMENTS.len()];
        let integrand = Expr::mul([
            power(&affine(x, constant, slope), m),
            power(&call("sinh", &affine(x, offset, rate)), n),
        ]);
        cases.push((
            format!("rubi-6 curated polynomial sinh power {index}"),
            integrand,
        ));
    }
}

fn cosh_powers(x: &Expr, cases: &mut Vec<(String, Expr)>) {
    let shapes = [
        (1, 1),
        (1, 2),
        (1, 3),
        (2, 1),
        (2, 2),
        (2, 3),
        (3, 1),
        (3, 2),
        (4, 1),
        (2, 4),
    ];
    for (index, (m, n)) in shapes.into_iter().enumerate() {
        let (constant, slope) = POLYNOMIALS[(index + 5) % POLYNOMIALS.len()];
        let (offset, rate) = ARGUMENTS[(index + 3) % ARGUMENTS.len()];
        let integrand = Expr::mul([
            power(&affine(x, constant, slope), m),
            power(&call("cosh", &affine(x, offset, rate)), n),
        ]);
        cases.push((
            format!("rubi-6 curated polynomial cosh power {index}"),
            integrand,
        ));
    }
}

fn tanh_sech_squares(x: &Expr, cases: &mut Vec<(String, Expr)>) {
    for (index, (m, n)) in [(1, 1), (1, 2), (1, 3), (1, 4), (2, 1), (2, 3), (2, 5)]
        .into_iter()
        .enumerate()
    {
        let (constant, slope) = POLYNOMIALS[(index + 2) % POLYNOMIALS.len()];
        let (offset, rate) = ARGUMENTS[(index + 5) % ARGUMENTS.len()];
        let argument = affine(x, offset, rate);
        let integrand = Expr::mul([
            power(&affine(x, constant, slope), m),
            power(&call("tanh", &argument), n),
            power(&call("sech", &argument), 2),
        ]);
        cases.push((
            format!("rubi-6 curated polynomial tanh sech squared {index}"),
            integrand,
        ));
    }
}

fn coth_csch_squares(x: &Expr, cases: &mut Vec<(String, Expr)>) {
    for (index, (m, n)) in [(1, 1), (1, 2), (1, 3), (1, 4), (2, 1), (2, 3), (2, 5)]
        .into_iter()
        .enumerate()
    {
        let (constant, slope) = POLYNOMIALS[(index + 3) % POLYNOMIALS.len()];
        let (offset, rate) = ARGUMENTS[(index + 6) % ARGUMENTS.len()];
        let argument = affine(x, offset, rate);
        let integrand = Expr::mul([
            power(&affine(x, constant, slope), m),
            power(&call("coth", &argument), n),
            power(&call("csch", &argument), 2),
        ]);
        cases.push((
            format!("rubi-6 curated polynomial coth csch squared {index}"),
            integrand,
        ));
    }
}

fn sech_squares(x: &Expr, cases: &mut Vec<(String, Expr)>) {
    for index in 0..3 {
        let (constant, slope) = POLYNOMIALS[(index + 1) % POLYNOMIALS.len()];
        let (offset, rate) = ARGUMENTS[(index + 2) % ARGUMENTS.len()];
        let integrand = Expr::mul([
            affine(x, constant, slope),
            power(&call("sech", &affine(x, offset, rate)), 2),
        ]);
        cases.push((
            format!("rubi-6 curated polynomial sech squared {index}"),
            integrand,
        ));
    }
}

fn csch_squares(x: &Expr, cases: &mut Vec<(String, Expr)>) {
    for index in 0..3 {
        let (constant, slope) = POLYNOMIALS[(index + 4) % POLYNOMIALS.len()];
        let (offset, rate) = ARGUMENTS[(index + 4) % ARGUMENTS.len()];
        let integrand = Expr::mul([
            affine(x, constant, slope),
            power(&call("csch", &affine(x, offset, rate)), 2),
        ]);
        cases.push((
            format!("rubi-6 curated polynomial csch squared {index}"),
            integrand,
        ));
    }
}

fn tanh_even_powers(x: &Expr, cases: &mut Vec<(String, Expr)>) {
    for (index, n) in [2, 4, 6].into_iter().enumerate() {
        let (constant, slope) = POLYNOMIALS[(index + 2) % POLYNOMIALS.len()];
        let (offset, rate) = ARGUMENTS[(index + 3) % ARGUMENTS.len()];
        let integrand = Expr::mul([
            affine(x, constant, slope),
            power(&call("tanh", &affine(x, offset, rate)), n),
        ]);
        cases.push((
            format!("rubi-6 curated linear tanh even power {index}"),
            integrand,
        ));
    }
}

fn coth_even_powers(x: &Expr, cases: &mut Vec<(String, Expr)>) {
    for (index, n) in [2, 4, 6].into_iter().enumerate() {
        let (constant, slope) = POLYNOMIALS[(index + 3) % POLYNOMIALS.len()];
        let (offset, rate) = ARGUMENTS[(index + 5) % ARGUMENTS.len()];
        let integrand = Expr::mul([
            affine(x, constant, slope),
            power(&call("coth", &affine(x, offset, rate)), n),
        ]);
        cases.push((
            format!("rubi-6 curated linear coth even power {index}"),
            integrand,
        ));
    }
}

fn sech_even_powers(x: &Expr, cases: &mut Vec<(String, Expr)>) {
    for (index, n) in [2, 4, 4].into_iter().enumerate() {
        let (constant, slope) = POLYNOMIALS[(index + 4) % POLYNOMIALS.len()];
        let (offset, rate) = ARGUMENTS[(index + 1) % ARGUMENTS.len()];
        let integrand = Expr::mul([
            affine(x, constant, slope),
            power(&call("sech", &affine(x, offset, rate)), n),
        ]);
        cases.push((
            format!("rubi-6 curated linear sech even power {index}"),
            integrand,
        ));
    }
}

fn csch_even_powers(x: &Expr, cases: &mut Vec<(String, Expr)>) {
    for (index, n) in [2, 4, 6].into_iter().enumerate() {
        let (constant, slope) = POLYNOMIALS[(index + 5) % POLYNOMIALS.len()];
        let (offset, rate) = ARGUMENTS[(index + 2) % ARGUMENTS.len()];
        let integrand = Expr::mul([
            affine(x, constant, slope),
            power(&call("csch", &affine(x, offset, rate)), n),
        ]);
        cases.push((
            format!("rubi-6 curated linear csch even power {index}"),
            integrand,
        ));
    }
}

fn sech_tanh_products(x: &Expr, cases: &mut Vec<(String, Expr)>) {
    for (index, n) in [1, 2, 3, 4, 5].into_iter().enumerate() {
        let (constant, slope) = POLYNOMIALS[(index + 6) % POLYNOMIALS.len()];
        let (offset, rate) = ARGUMENTS[(index + 2) % ARGUMENTS.len()];
        let argument = affine(x, offset, rate);
        let integrand = Expr::mul([
            affine(x, constant, slope),
            power(&call("sech", &argument), n),
            call("tanh", &argument),
        ]);
        cases.push((
            format!("rubi-6 curated linear sech tanh {index}"),
            integrand,
        ));
    }
}

fn csch_coth_products(x: &Expr, cases: &mut Vec<(String, Expr)>) {
    for (index, n) in [1, 2, 3, 4, 5].into_iter().enumerate() {
        let (constant, slope) = POLYNOMIALS[index % POLYNOMIALS.len()];
        let (offset, rate) = ARGUMENTS[(index + 4) % ARGUMENTS.len()];
        let argument = affine(x, offset, rate);
        let integrand = Expr::mul([
            affine(x, constant, slope),
            power(&call("csch", &argument), n),
            call("coth", &argument),
        ]);
        cases.push((
            format!("rubi-6 curated linear csch coth {index}"),
            integrand,
        ));
    }
}

fn affine(x: &Expr, constant: i64, slope: i64) -> Expr {
    Expr::add([
        Expr::integer(constant),
        Expr::mul([Expr::integer(slope), x.clone()]),
    ])
}

fn power(base: &Expr, exponent: i64) -> Expr {
    Expr::pow(base.clone(), exponent).expect("valid fixture power")
}

fn call(name: &str, argument: &Expr) -> Expr {
    Expr::apply(name, [argument.clone()])
}
