use super::{Expr, Polynomial};

pub(super) fn cyclic(n: usize) -> Vec<Polynomial> {
    let x = variables("x", n);
    polynomials(
        (1..n)
            .map(|degree| {
                Expr::add(
                    (0..n)
                        .map(|start| Expr::mul((start..start + degree).map(|i| x[i % n].clone()))),
                )
            })
            .chain([sub(Expr::mul(x.iter().cloned()), Expr::integer(1))]),
    )
}

pub(super) fn katsura(n: i32) -> Vec<Polynomial> {
    let u = variables("u", usize::try_from(n + 1).unwrap());
    let at = |i: i32| u[i.unsigned_abs() as usize].clone();
    let linear = sub(Expr::add((-n..=n).map(at)), Expr::integer(1));
    polynomials(std::iter::once(linear).chain((0..n).map(|k| {
        sub(
            Expr::add(
                (-n..=n)
                    .filter(|&i| (k - i).abs() <= n)
                    .map(|i| Expr::mul([at(i), at(k - i)])),
            ),
            at(k),
        )
    })))
}

fn variables(prefix: &str, n: usize) -> Vec<Expr> {
    (0..n)
        .map(|i| Expr::symbol(format!("{prefix}{i:02}")))
        .collect()
}

fn sub(left: Expr, right: Expr) -> Expr {
    Expr::add([left, Expr::mul([Expr::integer(-1), right])])
}

fn polynomials(expressions: impl IntoIterator<Item = Expr>) -> Vec<Polynomial> {
    expressions
        .into_iter()
        .map(|expression| Polynomial::from_expr(&expression).unwrap())
        .collect()
}
