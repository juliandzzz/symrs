use super::*;

pub(super) const CASES: &[Witness] = &[
    ("rubi-6.1.12-22", |x| {
        Some(Expr::mul([
            unary(
                "sinh",
                Expr::mul([Expr::integer(3), raise(x.clone(), rational(-1, 2))?]),
            ),
            raise(x.clone(), Expr::integer(-1))?,
        ]))
    }),
    ("rubi-6.1.12-23", |x| {
        Some(Expr::mul([
            unary(
                "cosh",
                Expr::mul([Expr::integer(5), raise(x.clone(), Expr::integer(2))?]),
            ),
            raise(x.clone(), Expr::integer(-1))?,
        ]))
    }),
    ("rubi-6.1.12-76", |x| {
        Some(Expr::mul([
            raise(x.clone(), Expr::integer(-2))?,
            raise(
                unary(
                    "sinh",
                    Expr::add([
                        Expr::integer(6),
                        Expr::mul([Expr::integer(6), raise(x.clone(), Expr::integer(-1))?]),
                    ]),
                ),
                rational(1, 3),
            )?,
            unary(
                "cosh",
                Expr::add([
                    Expr::integer(6),
                    Expr::mul([Expr::integer(6), raise(x.clone(), Expr::integer(-1))?]),
                ]),
            ),
        ]))
    }),
    ("rubi-6.1.12-77", |x| {
        Some(Expr::mul([
            raise(x.clone(), Expr::integer(2))?,
            raise(
                unary(
                    "cosh",
                    Expr::add([
                        Expr::integer(1),
                        Expr::mul([Expr::integer(1), raise(x.clone(), Expr::integer(3))?]),
                    ]),
                ),
                Expr::integer(1),
            )?,
            unary(
                "sinh",
                Expr::add([
                    Expr::integer(1),
                    Expr::mul([Expr::integer(1), raise(x.clone(), Expr::integer(3))?]),
                ]),
            ),
        ]))
    }),
    ("rubi-6.1.13-10", |x| {
        Some(Expr::mul([
            Expr::add([Expr::integer(1), Expr::mul([Expr::integer(8), x.clone()])]),
            unary(
                "sinh",
                Expr::add([
                    Expr::integer(9),
                    Expr::mul([Expr::integer(1), x.clone()]),
                    Expr::mul([Expr::integer(4), raise(x.clone(), Expr::integer(2))?]),
                ]),
            ),
        ]))
    }),
    ("rubi-6.1.13-11", |x| {
        Some(Expr::mul([
            Expr::add([Expr::integer(2), Expr::mul([Expr::integer(5), x.clone()])]),
            unary(
                "cosh",
                Expr::add([
                    Expr::integer(6),
                    Expr::mul([Expr::integer(4), x.clone()]),
                    Expr::mul([Expr::integer(5), raise(x.clone(), Expr::integer(2))?]),
                ]),
            ),
        ]))
    }),
    ("rubi-6.7.8-6", |x| {
        Some(unary(
            "sinh",
            Expr::mul([
                Expr::integer(2),
                Expr::add([
                    Expr::integer(9),
                    Expr::mul([
                        Expr::integer(5),
                        unary(
                            "log",
                            Expr::mul([Expr::integer(1), raise(x.clone(), Expr::integer(1))?]),
                        ),
                    ]),
                ]),
            ]),
        ))
    }),
    ("rubi-6.7.8-7", |x| {
        Some(unary(
            "cosh",
            Expr::mul([
                Expr::integer(6),
                Expr::add([
                    Expr::integer(3),
                    Expr::mul([
                        Expr::integer(8),
                        unary(
                            "log",
                            Expr::mul([Expr::integer(1), raise(x.clone(), Expr::integer(2))?]),
                        ),
                    ]),
                ]),
            ]),
        ))
    }),
    ("rubi-6.7.8-18", |x| {
        Some(Expr::mul([
            raise(Expr::mul([Expr::integer(3), x.clone()]), Expr::integer(-2))?,
            unary(
                "sinh",
                Expr::mul([
                    Expr::integer(9),
                    Expr::add([
                        Expr::integer(6),
                        Expr::mul([
                            Expr::integer(4),
                            unary(
                                "log",
                                Expr::mul([Expr::integer(4), raise(x.clone(), rational(-5, 2))?]),
                            ),
                        ]),
                    ]),
                ]),
            ),
        ]))
    }),
    ("rubi-6.7.8-19", |x| {
        Some(Expr::mul([
            raise(Expr::mul([Expr::integer(1), x.clone()]), Expr::integer(-2))?,
            unary(
                "cosh",
                Expr::mul([
                    Expr::integer(4),
                    Expr::add([
                        Expr::integer(8),
                        Expr::mul([
                            Expr::integer(6),
                            unary(
                                "log",
                                Expr::mul([Expr::integer(5), raise(x.clone(), Expr::integer(3))?]),
                            ),
                        ]),
                    ]),
                ]),
            ),
        ]))
    }),
];
