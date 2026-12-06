use super::*;

pub(super) const CASES: &[Witness] = &[
    ("rubi-4.3.2.1-12", |x| {
        Some(Expr::mul([
            Expr::add([
                Expr::integer(3),
                Expr::mul([
                    Expr::integer(3),
                    unary(
                        "tan",
                        Expr::add([rational(-2, 3), Expr::mul([Expr::integer(4), x.clone()])]),
                    ),
                ]),
            ]),
            raise(
                Expr::add([
                    Expr::integer(6),
                    Expr::mul([
                        Expr::integer(-6),
                        unary(
                            "tan",
                            Expr::add([rational(-2, 3), Expr::mul([Expr::integer(4), x.clone()])]),
                        ),
                    ]),
                ]),
                Expr::integer(-1),
            )?,
        ]))
    }),
    ("rubi-4.5.1.2-9", |x| {
        Some(Expr::mul([
            unary(
                "csc",
                Expr::add([Expr::integer(1), Expr::mul([Expr::integer(1), x.clone()])]),
            ),
            raise(
                Expr::add([
                    Expr::integer(8),
                    Expr::mul([
                        Expr::integer(8),
                        unary(
                            "csc",
                            Expr::add([Expr::integer(1), Expr::mul([Expr::integer(1), x.clone()])]),
                        ),
                    ]),
                ]),
                rational(1, 2),
            )?,
        ]))
    }),
    ("rubi-4.5.1.2-11", |x| {
        Some(Expr::mul([
            unary(
                "csc",
                Expr::add([Expr::integer(9), Expr::mul([Expr::integer(4), x.clone()])]),
            ),
            raise(
                Expr::add([
                    Expr::integer(9),
                    Expr::mul([
                        Expr::integer(9),
                        unary(
                            "csc",
                            Expr::add([Expr::integer(9), Expr::mul([Expr::integer(4), x.clone()])]),
                        ),
                    ]),
                ]),
                Expr::integer(-1),
            )?,
        ]))
    }),
    ("rubi-4.5.1.2-21", |x| {
        Some(Expr::mul([
            raise(
                Expr::add([
                    Expr::integer(8),
                    Expr::mul([
                        Expr::integer(8),
                        unary(
                            "csc",
                            Expr::add([Expr::integer(4), Expr::mul([Expr::integer(1), x.clone()])]),
                        ),
                    ]),
                ]),
                rational(1, 2),
            )?,
            raise(
                Expr::mul([
                    Expr::integer(4),
                    unary(
                        "csc",
                        Expr::add([Expr::integer(4), Expr::mul([Expr::integer(1), x.clone()])]),
                    ),
                ]),
                rational(-1, 2),
            )?,
        ]))
    }),
    ("rubi-4.5.2.2-7", |x| {
        Some(Expr::mul([
            unary(
                "csc",
                Expr::add([rational(1, 2), Expr::mul([rational(1, 2), x.clone()])]),
            ),
            raise(
                Expr::add([
                    Expr::integer(2),
                    Expr::mul([
                        Expr::integer(2),
                        unary(
                            "csc",
                            Expr::add([rational(1, 2), Expr::mul([rational(1, 2), x.clone()])]),
                        ),
                    ]),
                ]),
                Expr::integer(3),
            )?,
            raise(
                Expr::add([
                    Expr::integer(3),
                    Expr::mul([
                        Expr::integer(-3),
                        unary(
                            "csc",
                            Expr::add([rational(1, 2), Expr::mul([rational(1, 2), x.clone()])]),
                        ),
                    ]),
                ]),
                rational(1, 2),
            )?,
        ]))
    }),
    ("rubi-4.5.4.1-6", |x| {
        Some(Expr::mul([
            raise(
                Expr::mul([
                    Expr::integer(5),
                    unary(
                        "csc",
                        Expr::add([Expr::integer(6), Expr::mul([Expr::integer(5), x.clone()])]),
                    ),
                ]),
                rational(-1, 3),
            )?,
            Expr::add([
                Expr::integer(1),
                Expr::mul([
                    Expr::integer(2),
                    raise(
                        unary(
                            "csc",
                            Expr::add([Expr::integer(6), Expr::mul([Expr::integer(5), x.clone()])]),
                        ),
                        Expr::integer(2),
                    )?,
                ]),
            ]),
        ]))
    }),
    ("rubi-4.7.8-4", |x| {
        Some(unary(
            "sin",
            Expr::mul([
                Expr::integer(4),
                Expr::add([
                    Expr::integer(5),
                    Expr::mul([
                        Expr::integer(2),
                        unary(
                            "log",
                            Expr::mul([Expr::integer(8), raise(x.clone(), rational(-5, 2))?]),
                        ),
                    ]),
                ]),
            ]),
        ))
    }),
    ("rubi-4.7.8-5", |x| {
        Some(unary(
            "cos",
            Expr::mul([
                Expr::integer(5),
                Expr::add([
                    Expr::integer(6),
                    Expr::mul([
                        Expr::integer(1),
                        unary(
                            "log",
                            Expr::mul([Expr::integer(9), raise(x.clone(), rational(-1, 2))?]),
                        ),
                    ]),
                ]),
            ]),
        ))
    }),
    ("rubi-4.7.8-16", |x| {
        Some(Expr::mul([
            raise(Expr::mul([Expr::integer(6), x.clone()]), rational(-5, 2))?,
            unary(
                "sin",
                Expr::mul([
                    Expr::integer(9),
                    Expr::add([
                        Expr::integer(5),
                        Expr::mul([
                            Expr::integer(8),
                            unary(
                                "log",
                                Expr::mul([Expr::integer(4), raise(x.clone(), rational(5, 2))?]),
                            ),
                        ]),
                    ]),
                ]),
            ),
        ]))
    }),
    ("rubi-4.7.8-17", |x| {
        Some(Expr::mul([
            raise(Expr::mul([Expr::integer(8), x.clone()]), rational(-3, 2))?,
            unary(
                "cos",
                Expr::mul([
                    Expr::integer(6),
                    Expr::add([
                        Expr::integer(5),
                        Expr::mul([
                            Expr::integer(3),
                            unary(
                                "log",
                                Expr::mul([Expr::integer(5), raise(x.clone(), Expr::integer(-2))?]),
                            ),
                        ]),
                    ]),
                ]),
            ),
        ]))
    }),
];
