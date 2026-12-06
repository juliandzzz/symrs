use super::*;

pub(super) const CASES: &[Witness] = &[
    ("rubi-4.1.13-14", |x| {
        Some(Expr::mul([
            Expr::add([Expr::integer(2), Expr::mul([Expr::integer(4), x.clone()])]),
            unary(
                "sin",
                Expr::add([
                    Expr::integer(5),
                    Expr::mul([Expr::integer(5), x.clone()]),
                    Expr::mul([Expr::integer(5), raise(x.clone(), Expr::integer(2))?]),
                ]),
            ),
        ]))
    }),
    ("rubi-4.1.13-15", |x| {
        Some(Expr::mul([
            Expr::add([Expr::integer(1), Expr::mul([Expr::integer(6), x.clone()])]),
            unary(
                "cos",
                Expr::add([
                    Expr::integer(8),
                    Expr::mul([Expr::integer(1), x.clone()]),
                    Expr::mul([Expr::integer(3), raise(x.clone(), Expr::integer(2))?]),
                ]),
            ),
        ]))
    }),
    ("rubi-4.1.2.1-4", |x| {
        Some(Expr::mul([
            Expr::add([
                Expr::integer(4),
                Expr::mul([
                    Expr::integer(5),
                    unary(
                        "sin",
                        Expr::add([Expr::integer(2), Expr::mul([Expr::integer(8), x.clone()])]),
                    ),
                ]),
            ]),
            Expr::add([
                Expr::integer(9),
                Expr::mul([
                    Expr::integer(3),
                    unary(
                        "sin",
                        Expr::add([Expr::integer(2), Expr::mul([Expr::integer(8), x.clone()])]),
                    ),
                ]),
            ]),
        ]))
    }),
    ("rubi-4.1.2.1-8", |x| {
        Some(Expr::mul([
            raise(
                Expr::add([
                    rational(-2, 3),
                    Expr::mul([
                        rational(-2, 3),
                        unary(
                            "sin",
                            Expr::add([rational(-1, 2), Expr::mul([Expr::integer(1), x.clone()])]),
                        ),
                    ]),
                ]),
                rational(1, 2),
            )?,
            raise(
                Expr::add([
                    rational(2, 3),
                    Expr::mul([
                        rational(-2, 3),
                        unary(
                            "sin",
                            Expr::add([rational(-1, 2), Expr::mul([Expr::integer(1), x.clone()])]),
                        ),
                    ]),
                ]),
                Expr::integer(-2),
            )?,
        ]))
    }),
    ("rubi-4.1.2.1-19", |x| {
        Some(Expr::mul([
            raise(
                Expr::add([
                    Expr::integer(1),
                    Expr::mul([
                        Expr::integer(-1),
                        unary(
                            "sin",
                            Expr::add([rational(-2, 3), Expr::mul([rational(1, 2), x.clone()])]),
                        ),
                    ]),
                ]),
                Expr::integer(-2),
            )?,
            Expr::add([
                Expr::integer(1),
                Expr::mul([
                    rational(1, 2),
                    unary(
                        "sin",
                        Expr::add([rational(-2, 3), Expr::mul([rational(1, 2), x.clone()])]),
                    ),
                ]),
            ]),
        ]))
    }),
    ("rubi-4.1.4.1-5", |x| {
        Some(Expr::mul([
            raise(
                Expr::mul([
                    Expr::integer(-8),
                    unary(
                        "sin",
                        Expr::add([rational(2, 3), Expr::mul([Expr::integer(9), x.clone()])]),
                    ),
                ]),
                rational(-1, 2),
            )?,
            Expr::add([
                Expr::integer(-3),
                Expr::mul([
                    Expr::integer(9),
                    raise(
                        unary(
                            "sin",
                            Expr::add([rational(2, 3), Expr::mul([Expr::integer(9), x.clone()])]),
                        ),
                        Expr::integer(2),
                    )?,
                ]),
            ]),
        ]))
    }),
    ("rubi-4.1.5-8", |x| {
        Some(Expr::mul([
            Expr::integer(1),
            raise(
                Expr::add([
                    Expr::mul([
                        Expr::integer(4),
                        unary(
                            "cos",
                            Expr::add([Expr::integer(6), Expr::mul([Expr::integer(8), x.clone()])]),
                        ),
                    ]),
                    Expr::mul([
                        Expr::integer(3),
                        unary(
                            "sin",
                            Expr::add([Expr::integer(6), Expr::mul([Expr::integer(8), x.clone()])]),
                        ),
                    ]),
                ]),
                Expr::integer(-2),
            )?,
        ]))
    }),
    ("rubi-4.1.6-27", |x| {
        Some(Expr::mul([
            Expr::add([
                Expr::integer(3),
                Expr::mul([
                    Expr::integer(2),
                    unary(
                        "cos",
                        Expr::add([Expr::integer(1), Expr::mul([Expr::integer(8), x.clone()])]),
                    ),
                ]),
                Expr::mul([
                    Expr::integer(6),
                    unary(
                        "sin",
                        Expr::add([Expr::integer(1), Expr::mul([Expr::integer(8), x.clone()])]),
                    ),
                ]),
            ]),
            raise(
                Expr::add([
                    Expr::integer(5),
                    Expr::mul([
                        Expr::integer(6),
                        unary(
                            "cos",
                            Expr::add([Expr::integer(1), Expr::mul([Expr::integer(8), x.clone()])]),
                        ),
                    ]),
                    Expr::mul([
                        Expr::integer(8),
                        unary(
                            "sin",
                            Expr::add([Expr::integer(1), Expr::mul([Expr::integer(8), x.clone()])]),
                        ),
                    ]),
                ]),
                Expr::integer(-1),
            )?,
        ]))
    }),
    ("rubi-4.1.6-28", |x| {
        Some(Expr::mul([
            Expr::add([
                Expr::integer(3),
                Expr::mul([
                    Expr::integer(5),
                    unary(
                        "sin",
                        Expr::add([Expr::integer(8), Expr::mul([Expr::integer(4), x.clone()])]),
                    ),
                ]),
            ]),
            raise(
                Expr::add([
                    Expr::integer(3),
                    Expr::mul([
                        Expr::integer(2),
                        unary(
                            "cos",
                            Expr::add([Expr::integer(8), Expr::mul([Expr::integer(4), x.clone()])]),
                        ),
                    ]),
                    Expr::mul([
                        Expr::integer(1),
                        unary(
                            "sin",
                            Expr::add([Expr::integer(8), Expr::mul([Expr::integer(4), x.clone()])]),
                        ),
                    ]),
                ]),
                Expr::integer(-1),
            )?,
        ]))
    }),
    ("rubi-4.1.6-29", |x| {
        Some(Expr::mul([
            Expr::add([
                rational(-1, 2),
                Expr::mul([
                    Expr::integer(1),
                    unary(
                        "cos",
                        Expr::add([Expr::integer(2), Expr::mul([Expr::integer(6), x.clone()])]),
                    ),
                ]),
            ]),
            raise(
                Expr::add([
                    Expr::integer(8),
                    Expr::mul([
                        Expr::integer(-8),
                        unary(
                            "cos",
                            Expr::add([Expr::integer(2), Expr::mul([Expr::integer(6), x.clone()])]),
                        ),
                    ]),
                    Expr::mul([
                        Expr::integer(8),
                        unary(
                            "sin",
                            Expr::add([Expr::integer(2), Expr::mul([Expr::integer(6), x.clone()])]),
                        ),
                    ]),
                ]),
                Expr::integer(-1),
            )?,
        ]))
    }),
];
