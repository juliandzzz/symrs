use super::*;

pub(super) const CASES: &[Witness] = &[
    ("rubi-5.3.4-22", |x| {
        Some(Expr::mul([
            Expr::integer(1),
            raise(
                Expr::add([
                    Expr::integer(5),
                    Expr::mul([Expr::integer(5), raise(x.clone(), Expr::integer(2))?]),
                ]),
                Expr::integer(-1),
            )?,
            raise(
                Expr::add([
                    Expr::integer(3),
                    Expr::mul([
                        Expr::integer(8),
                        unary("ArcTan", Expr::mul([Expr::integer(1), x.clone()])),
                    ]),
                ]),
                Expr::integer(-1),
            )?,
        ]))
    }),
    ("rubi-5.3.4-24", |x| {
        Some(Expr::mul([
            raise(
                Expr::add([
                    Expr::integer(9),
                    Expr::mul([
                        Expr::integer(2),
                        unary("ArcTan", Expr::mul([Expr::integer(3), x.clone()])),
                    ]),
                ]),
                rational(-1, 2),
            )?,
            raise(
                Expr::add([
                    Expr::integer(1),
                    Expr::mul([Expr::integer(9), raise(x.clone(), Expr::integer(2))?]),
                ]),
                Expr::integer(-1),
            )?,
        ]))
    }),
    ("rubi-5.3.6-16", |x| {
        Some(Expr::mul([
            unary(
                "exp",
                Expr::mul([
                    Expr::integer(3),
                    unary("ArcTan", Expr::mul([Expr::integer(-1), x.clone()])),
                ]),
            ),
            raise(
                Expr::add([
                    Expr::integer(1),
                    Expr::mul([Expr::integer(1), raise(x.clone(), Expr::integer(2))?]),
                ]),
                Expr::integer(-1),
            )?,
        ]))
    }),
    ("rubi-5.3.7-22", |x| {
        ratio(
            Expr::integer(1),
            Expr::mul([
                raise(
                    Expr::add([
                        rational(-2, 3),
                        Expr::mul([Expr::integer(-4), raise(x.clone(), Expr::integer(2))?]),
                    ]),
                    rational(1, 2),
                )?,
                unary(
                    "ArcTan",
                    Expr::mul([
                        Expr::integer(2),
                        x.clone(),
                        raise(
                            raise(
                                Expr::add([
                                    rational(-2, 3),
                                    Expr::mul([
                                        Expr::integer(-4),
                                        raise(x.clone(), Expr::integer(2))?,
                                    ]),
                                ]),
                                rational(1, 2),
                            )?,
                            Expr::integer(-1),
                        )?,
                    ]),
                ),
            ]),
        )
    }),
];
