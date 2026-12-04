use super::*;

pub(super) const CASES: &[Witness] = &[
    ("rubi-2.3-13", |x| {
        Some(unary(
            "exp",
            Expr::add([
                Expr::integer(5),
                Expr::mul([
                    Expr::integer(5),
                    Expr::add([Expr::integer(3), Expr::mul([Expr::integer(4), x.clone()])]),
                ]),
            ]),
        ))
    }),
    ("rubi-2.3-49", |x| {
        Some(Expr::mul([
            Expr::add([Expr::integer(3), Expr::mul([Expr::integer(6), x.clone()])]),
            unary(
                "exp",
                Expr::add([
                    Expr::integer(6),
                    Expr::mul([Expr::integer(2), x.clone()]),
                    Expr::mul([Expr::integer(2), raise(x.clone(), Expr::integer(2))?]),
                ]),
            ),
        ]))
    }),
    ("rubi-2.3-51", |x| {
        Some(Expr::mul([
            unary(
                "exp",
                Expr::add([
                    Expr::integer(5),
                    Expr::mul([Expr::integer(9), x.clone()]),
                    Expr::mul([Expr::integer(1), raise(x.clone(), Expr::integer(2))?]),
                ]),
            ),
            raise(
                Expr::add([Expr::integer(9), Expr::mul([Expr::integer(2), x.clone()])]),
                Expr::integer(-1),
            )?,
        ]))
    }),
];
