use super::*;

pub(super) const CASES: &[Witness] = &[
    ("rubi-4.1.6-39", |x| {
        Some(Expr::mul([
            Expr::add([
                Expr::mul([
                    Expr::integer(1),
                    unary(
                        "cos",
                        Expr::add([Expr::integer(-5), Expr::mul([Expr::integer(3), x.clone()])]),
                    ),
                ]),
                Expr::mul([
                    Expr::integer(-4),
                    unary(
                        "sin",
                        Expr::add([Expr::integer(-5), Expr::mul([Expr::integer(3), x.clone()])]),
                    ),
                ]),
            ]),
            raise(
                Expr::add([
                    Expr::mul([
                        Expr::integer(-2),
                        unary(
                            "cos",
                            Expr::add([
                                Expr::integer(-5),
                                Expr::mul([Expr::integer(3), x.clone()]),
                            ]),
                        ),
                    ]),
                    Expr::mul([
                        rational(-1, 2),
                        unary(
                            "sin",
                            Expr::add([
                                Expr::integer(-5),
                                Expr::mul([Expr::integer(3), x.clone()]),
                            ]),
                        ),
                    ]),
                ]),
                rational(3, 2),
            )?,
        ]))
    }),
    ("rubi-4.1.6-44", |x| {
        Some(Expr::mul([
            Expr::add([
                Expr::integer(2),
                Expr::mul([
                    Expr::integer(8),
                    unary(
                        "cos",
                        Expr::add([Expr::integer(8), Expr::mul([Expr::integer(9), x.clone()])]),
                    ),
                ]),
                Expr::mul([
                    Expr::integer(2),
                    unary(
                        "sin",
                        Expr::add([Expr::integer(8), Expr::mul([Expr::integer(9), x.clone()])]),
                    ),
                ]),
            ]),
            raise(
                Expr::add([
                    Expr::integer(8),
                    Expr::mul([
                        Expr::integer(1),
                        unary(
                            "cos",
                            Expr::add([Expr::integer(8), Expr::mul([Expr::integer(9), x.clone()])]),
                        ),
                    ]),
                    Expr::mul([
                        Expr::integer(4),
                        unary(
                            "sin",
                            Expr::add([Expr::integer(8), Expr::mul([Expr::integer(9), x.clone()])]),
                        ),
                    ]),
                ]),
                Expr::integer(-2),
            )?,
        ]))
    }),
    ("rubi-4.1.6-45", |x| {
        Some(Expr::mul([
            Expr::add([
                Expr::integer(5),
                Expr::mul([
                    Expr::integer(5),
                    unary(
                        "sin",
                        Expr::add([Expr::integer(2), Expr::mul([Expr::integer(1), x.clone()])]),
                    ),
                ]),
            ]),
            raise(
                Expr::add([
                    Expr::integer(3),
                    Expr::mul([
                        Expr::integer(4),
                        unary(
                            "cos",
                            Expr::add([Expr::integer(2), Expr::mul([Expr::integer(1), x.clone()])]),
                        ),
                    ]),
                    Expr::mul([
                        Expr::integer(3),
                        unary(
                            "sin",
                            Expr::add([Expr::integer(2), Expr::mul([Expr::integer(1), x.clone()])]),
                        ),
                    ]),
                ]),
                Expr::integer(-2),
            )?,
        ]))
    }),
    ("rubi-4.1.6-46", |x| {
        Some(Expr::mul([
            Expr::add([
                Expr::integer(2),
                Expr::mul([
                    Expr::integer(4),
                    unary(
                        "cos",
                        Expr::add([Expr::integer(8), Expr::mul([Expr::integer(6), x.clone()])]),
                    ),
                ]),
            ]),
            raise(
                Expr::add([
                    Expr::integer(4),
                    Expr::mul([
                        Expr::integer(2),
                        unary(
                            "cos",
                            Expr::add([Expr::integer(8), Expr::mul([Expr::integer(6), x.clone()])]),
                        ),
                    ]),
                    Expr::mul([
                        Expr::integer(6),
                        unary(
                            "sin",
                            Expr::add([Expr::integer(8), Expr::mul([Expr::integer(6), x.clone()])]),
                        ),
                    ]),
                ]),
                Expr::integer(-2),
            )?,
        ]))
    }),
    ("rubi-4.1.7-4", |x| {
        Some(Expr::mul([
            Expr::add([
                Expr::integer(4),
                Expr::mul([
                    Expr::integer(5),
                    raise(
                        unary(
                            "sin",
                            Expr::add([Expr::integer(2), Expr::mul([Expr::integer(8), x.clone()])]),
                        ),
                        Expr::integer(2),
                    )?,
                ]),
            ]),
            Expr::add([
                Expr::integer(9),
                Expr::mul([
                    Expr::integer(3),
                    raise(
                        unary(
                            "sin",
                            Expr::add([Expr::integer(2), Expr::mul([Expr::integer(8), x.clone()])]),
                        ),
                        Expr::integer(2),
                    )?,
                ]),
            ]),
        ]))
    }),
    ("rubi-4.1.7-14", |x| {
        raise(
            Expr::add([
                Expr::integer(2),
                Expr::mul([
                    Expr::integer(4),
                    raise(
                        unary(
                            "sin",
                            Expr::add([Expr::integer(5), Expr::mul([Expr::integer(5), x.clone()])]),
                        ),
                        Expr::integer(2),
                    )?,
                ]),
            ]),
            Expr::integer(2),
        )
    }),
    ("rubi-4.3.1.2-27", |x| {
        Some(Expr::mul([
            raise(
                Expr::add([
                    Expr::integer(5),
                    Expr::mul([
                        Expr::integer(4),
                        unary(
                            "tan",
                            Expr::add([Expr::integer(9), Expr::mul([Expr::integer(5), x.clone()])]),
                        ),
                    ]),
                ]),
                Expr::integer(2),
            )?,
            raise(
                unary(
                    "sec",
                    Expr::add([Expr::integer(9), Expr::mul([Expr::integer(5), x.clone()])]),
                ),
                Expr::integer(-1),
            )?,
        ]))
    }),
    ("rubi-4.3.12-6", |x| {
        Some(Expr::mul([
            Expr::add([Expr::integer(2), Expr::mul([Expr::integer(4), x.clone()])]),
            unary(
                "tan",
                Expr::add([
                    Expr::integer(5),
                    Expr::mul([Expr::integer(9), x.clone()]),
                    Expr::mul([Expr::integer(9), raise(x.clone(), Expr::integer(2))?]),
                ]),
            ),
        ]))
    }),
    ("rubi-4.3.12-7", |x| {
        Some(Expr::mul([
            Expr::add([Expr::integer(2), Expr::mul([Expr::integer(8), x.clone()])]),
            unary(
                "cot",
                Expr::add([
                    Expr::integer(8),
                    Expr::mul([Expr::integer(2), x.clone()]),
                    Expr::mul([Expr::integer(4), raise(x.clone(), Expr::integer(2))?]),
                ]),
            ),
        ]))
    }),
    ("rubi-4.3.2.1-6", |x| {
        Some(Expr::mul([
            Expr::add([
                Expr::integer(-2),
                Expr::mul([
                    Expr::integer(-9),
                    unary(
                        "tan",
                        Expr::add([Expr::integer(-8), Expr::mul([Expr::integer(-1), x.clone()])]),
                    ),
                ]),
            ]),
            Expr::add([
                Expr::integer(-2),
                Expr::mul([
                    Expr::integer(9),
                    unary(
                        "tan",
                        Expr::add([Expr::integer(-8), Expr::mul([Expr::integer(-1), x.clone()])]),
                    ),
                ]),
            ]),
        ]))
    }),
];
