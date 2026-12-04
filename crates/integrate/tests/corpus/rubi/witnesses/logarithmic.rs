use super::*;

pub(super) const CASES: &[Witness] = &[
    ("rubi-3.1.3-8", |x| {
        Some(Expr::mul([
            unary("log", Expr::mul([Expr::integer(-3), x.clone()])),
            raise(
                Expr::add([Expr::integer(3), Expr::mul([Expr::integer(9), x.clone()])]),
                Expr::integer(-1),
            )?,
        ]))
    }),
    ("rubi-3.5-7", |x| {
        Some(Expr::mul([
            Expr::add([
                Expr::integer(6),
                Expr::mul([
                    Expr::integer(3),
                    unary(
                        "log",
                        Expr::mul([
                            Expr::integer(8),
                            raise(
                                unary(
                                    "log",
                                    Expr::mul([
                                        Expr::integer(1),
                                        raise(x.clone(), Expr::integer(2))?,
                                    ]),
                                ),
                                Expr::integer(-2),
                            )?,
                        ]),
                    ),
                ]),
            ]),
            raise(x.clone(), Expr::integer(-1))?,
        ]))
    }),
];
