use super::*;

pub(super) const CASES: &[Witness] = &[
    ("rubi-4.1.0.1-5", |x| {
        Some(Expr::mul([
            raise(
                Expr::mul([
                    Expr::integer(8),
                    unary(
                        "sin",
                        Expr::add([Expr::integer(8), Expr::mul([Expr::integer(8), x.clone()])]),
                    ),
                ]),
                rational(-1, 2),
            )?,
            raise(
                Expr::mul([
                    Expr::integer(9),
                    unary(
                        "cos",
                        Expr::add([Expr::integer(8), Expr::mul([Expr::integer(8), x.clone()])]),
                    ),
                ]),
                rational(-3, 2),
            )?,
        ]))
    }),
    ("rubi-4.1.0.1-23", |x| {
        Some(Expr::mul([
            raise(
                Expr::mul([
                    rational(1, 2),
                    unary(
                        "sin",
                        Expr::add([Expr::integer(-6), Expr::mul([Expr::integer(-3), x.clone()])]),
                    ),
                ]),
                rational(-5, 2),
            )?,
            raise(
                Expr::mul([
                    Expr::integer(3),
                    unary(
                        "sec",
                        Expr::add([Expr::integer(-6), Expr::mul([Expr::integer(-3), x.clone()])]),
                    ),
                ]),
                rational(-1, 2),
            )?,
        ]))
    }),
    ("rubi-4.1.0.2-4", |x| {
        Some(Expr::mul([
            raise(
                Expr::mul([
                    Expr::integer(5),
                    unary(
                        "sin",
                        Expr::add([Expr::integer(9), Expr::mul([Expr::integer(1), x.clone()])]),
                    ),
                ]),
                Expr::integer(-1),
            )?,
            raise(
                Expr::mul([
                    Expr::integer(6),
                    unary(
                        "tan",
                        Expr::add([Expr::integer(9), Expr::mul([Expr::integer(1), x.clone()])]),
                    ),
                ]),
                Expr::integer(2),
            )?,
        ]))
    }),
    ("rubi-4.1.0.2-20", |x| {
        Some(Expr::mul([
            raise(
                Expr::mul([
                    Expr::integer(9),
                    unary(
                        "sec",
                        Expr::add([Expr::integer(5), Expr::mul([Expr::integer(3), x.clone()])]),
                    ),
                ]),
                rational(-1, 2),
            )?,
            raise(
                Expr::mul([
                    Expr::integer(5),
                    unary(
                        "tan",
                        Expr::add([Expr::integer(5), Expr::mul([Expr::integer(3), x.clone()])]),
                    ),
                ]),
                rational(-1, 2),
            )?,
        ]))
    }),
    ("rubi-4.1.0.3-4", |x| {
        Some(Expr::mul([
            raise(
                Expr::mul([
                    Expr::integer(8),
                    unary(
                        "csc",
                        Expr::add([Expr::integer(5), Expr::mul([Expr::integer(8), x.clone()])]),
                    ),
                ]),
                rational(5, 2),
            )?,
            raise(
                Expr::mul([
                    Expr::integer(3),
                    unary(
                        "sec",
                        Expr::add([Expr::integer(5), Expr::mul([Expr::integer(8), x.clone()])]),
                    ),
                ]),
                rational(-1, 2),
            )?,
        ]))
    }),
    ("rubi-4.1.10-7", |x| {
        Some(Expr::mul([
            unary(
                "sin",
                Expr::add([Expr::integer(2), Expr::mul([Expr::integer(2), x.clone()])]),
            ),
            raise(
                Expr::add([Expr::integer(9), Expr::mul([Expr::integer(9), x.clone()])]),
                Expr::integer(-1),
            )?,
        ]))
    }),
    ("rubi-4.1.12-28", |x| {
        Some(Expr::mul([
            unary(
                "sin",
                Expr::mul([Expr::integer(2), raise(x.clone(), Expr::integer(3))?]),
            ),
            raise(x.clone(), Expr::integer(-1))?,
        ]))
    }),
    ("rubi-4.1.12-29", |x| {
        Some(Expr::mul([
            unary(
                "cos",
                Expr::mul([Expr::integer(2), raise(x.clone(), rational(-1, 3))?]),
            ),
            raise(x.clone(), Expr::integer(-1))?,
        ]))
    }),
    ("rubi-4.1.12-96", |x| {
        Some(Expr::mul([
            raise(x.clone(), Expr::integer(1))?,
            raise(
                unary(
                    "sin",
                    Expr::add([
                        Expr::integer(8),
                        Expr::mul([Expr::integer(8), raise(x.clone(), Expr::integer(2))?]),
                    ]),
                ),
                rational(-3, 2),
            )?,
            unary(
                "cos",
                Expr::add([
                    Expr::integer(8),
                    Expr::mul([Expr::integer(8), raise(x.clone(), Expr::integer(2))?]),
                ]),
            ),
        ]))
    }),
    ("rubi-4.1.12-97", |x| {
        Some(Expr::mul([
            raise(x.clone(), Expr::integer(2))?,
            raise(
                unary(
                    "cos",
                    Expr::add([
                        Expr::integer(4),
                        Expr::mul([Expr::integer(1), raise(x.clone(), Expr::integer(3))?]),
                    ]),
                ),
                Expr::integer(1),
            )?,
            unary(
                "sin",
                Expr::add([
                    Expr::integer(4),
                    Expr::mul([Expr::integer(1), raise(x.clone(), Expr::integer(3))?]),
                ]),
            ),
        ]))
    }),
];
