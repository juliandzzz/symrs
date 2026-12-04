use super::*;

pub(super) const CASES: &[Witness] = &[
    ("rubi-4.7.9-85", |x| {
        Some(Expr::mul([
            raise(
                unary("sin", Expr::mul([Expr::integer(1), x.clone()])),
                Expr::integer(2),
            )?,
            raise(
                Expr::add([
                    Expr::mul([
                        Expr::integer(3),
                        unary("sin", Expr::mul([Expr::integer(1), x.clone()])),
                    ]),
                    Expr::mul([
                        Expr::integer(-3),
                        x.clone(),
                        unary("cos", Expr::mul([Expr::integer(1), x.clone()])),
                    ]),
                ]),
                Expr::integer(-2),
            )?,
        ]))
    }),
    ("rubi-4.7.9-86", |x| {
        Some(Expr::mul([
            raise(
                unary("cos", Expr::mul([Expr::integer(1), x.clone()])),
                Expr::integer(2),
            )?,
            raise(
                Expr::add([
                    Expr::mul([
                        Expr::integer(1),
                        unary("cos", Expr::mul([Expr::integer(1), x.clone()])),
                    ]),
                    Expr::mul([
                        Expr::integer(1),
                        x.clone(),
                        unary("sin", Expr::mul([Expr::integer(1), x.clone()])),
                    ]),
                ]),
                Expr::integer(-2),
            )?,
        ]))
    }),
];
