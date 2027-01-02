use symrs_algebra::{Expr, Polynomial};

pub(super) fn x(name: &str) -> Expr {
    Expr::symbol(name)
}

pub(super) fn power(base: Expr, exponent: u32) -> Expr {
    if exponent == 0 {
        Expr::integer(1)
    } else {
        Expr::pow(base, exponent).unwrap()
    }
}

pub(super) fn polynomial(expr: Expr) -> Polynomial {
    Polynomial::from_expr(&expr).unwrap()
}

pub(super) fn eisenstein(degree: u32, prime: i64) -> Expr {
    Expr::add([
        power(x("x"), degree),
        Expr::mul([Expr::integer(prime), x("x")]),
        Expr::integer(prime),
    ])
}

pub(super) fn degree_24_product() -> (Polynomial, Vec<(Expr, u32)>) {
    let factors = vec![
        (eisenstein(7, 2), 2),
        (eisenstein(5, 3), 1),
        (eisenstein(5, 5), 1),
    ];
    let product = Expr::mul(
        factors
            .iter()
            .map(|(factor, exp)| power(factor.clone(), *exp)),
    );
    (polynomial(product), factors)
}

pub(super) fn three_variable_product() -> (Polynomial, Vec<(Polynomial, u32)>) {
    let f = Expr::add([x("x"), x("y"), Expr::integer(1)]);
    let g = Expr::add([
        power(x("x"), 2),
        Expr::mul([Expr::integer(-1), x("y")]),
        Expr::integer(3),
    ]);
    let h = Expr::add([
        Expr::mul([Expr::integer(2), x("x")]),
        Expr::mul([Expr::integer(3), x("y")]),
        Expr::mul([Expr::integer(-1), x("z")]),
        Expr::integer(5),
    ]);
    let product = polynomial(Expr::mul([power(f.clone(), 2), g.clone(), h]));
    let h_monic = polynomial(Expr::add([
        x("x"),
        Expr::mul([Expr::rational(3, 2).unwrap(), x("y")]),
        Expr::mul([Expr::rational(-1, 2).unwrap(), x("z")]),
        Expr::rational(5, 2).unwrap(),
    ]));
    (
        product,
        vec![(polynomial(f), 2), (polynomial(g), 1), (h_monic, 1)],
    )
}

pub(super) fn cyclic_4() -> Vec<Polynomial> {
    let vars = [x("a"), x("b"), x("c"), x("d")];
    let mut system = (1..4)
        .map(|degree| {
            polynomial(Expr::add((0..4).map(|start| {
                Expr::mul((0..degree).map(|offset| vars[(start + offset) % 4].clone()))
            })))
        })
        .collect::<Vec<_>>();
    system.push(polynomial(Expr::add([Expr::mul(vars), Expr::integer(-1)])));
    system
}

pub(super) fn katsura(n: i32) -> Vec<Polynomial> {
    let u = |k: i32| x(&format!("u{}", k.unsigned_abs()));
    let linear = Expr::add((-n..=n).map(u).chain([Expr::integer(-1)]));
    std::iter::once(polynomial(linear))
        .chain((0..n).map(|k| {
            polynomial(Expr::add(
                (-n..=n)
                    .filter(|j| (k - j).abs() <= n)
                    .map(|j| Expr::mul([u(j), u(k - j)]))
                    .chain([Expr::mul([Expr::integer(-1), u(k)])]),
            ))
        }))
        .collect()
}
