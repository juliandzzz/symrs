use super::*;

pub(super) const CASES: &[Witness] = &[
    ("rubi-1.1.2.7-343", |x| {
        ratio(
            Expr::integer(1),
            Expr::mul([
                Expr::add([Expr::integer(-9), Expr::mul([Expr::integer(-6), x.clone()])]),
                raise(
                    Expr::add([
                        Expr::integer(-9),
                        Expr::mul([Expr::integer(8), raise(x.clone(), Expr::integer(2))?]),
                    ]),
                    rational(1, 4),
                )?,
            ]),
        )
    }),
    ("rubi-1.1.2.8-612", |x| {
        ratio(
            x.clone(),
            Expr::mul([
                Expr::add([rational(-2, 3), Expr::mul([rational(-2, 3), x.clone()])]),
                raise(
                    Expr::add([
                        Expr::integer(-4),
                        Expr::mul([Expr::integer(8), raise(x.clone(), Expr::integer(2))?]),
                    ]),
                    rational(3, 4),
                )?,
            ]),
        )
    }),
    ("rubi-1.1.3.2-5", |x| {
        Some(Expr::mul([
            raise(x.clone(), rational(-5, 2))?,
            raise(
                Expr::add([
                    Expr::integer(5),
                    Expr::mul([Expr::integer(6), raise(x.clone(), rational(-3, 2))?]),
                ]),
                Expr::integer(-1),
            )?,
        ]))
    }),
    ("rubi-1.1.3.2-9", |x| {
        Some(Expr::mul([
            raise(Expr::mul([Expr::integer(3), x.clone()]), Expr::integer(-2))?,
            raise(
                Expr::add([
                    Expr::integer(8),
                    Expr::mul([Expr::integer(8), raise(x.clone(), rational(1, 4))?]),
                ]),
                Expr::integer(3),
            )?,
        ]))
    }),
    ("rubi-1.1.3.3-26", |x| {
        ratio(
            Expr::integer(1),
            Expr::mul([
                raise(
                    Expr::add([
                        rational(-2, 3),
                        Expr::mul([Expr::integer(-4), raise(x.clone(), Expr::integer(2))?]),
                    ]),
                    rational(1, 3),
                )?,
                Expr::add([
                    rational(-1, 2),
                    Expr::mul([Expr::integer(1), raise(x.clone(), Expr::integer(2))?]),
                ]),
            ]),
        )
    }),
    ("rubi-1.1.3.3-27", |x| {
        ratio(
            Expr::integer(1),
            Expr::mul([
                raise(
                    Expr::add([
                        rational(-2, 3),
                        Expr::mul([Expr::integer(4), raise(x.clone(), Expr::integer(2))?]),
                    ]),
                    rational(1, 3),
                )?,
                Expr::add([
                    Expr::integer(-1),
                    Expr::mul([Expr::integer(-2), raise(x.clone(), Expr::integer(2))?]),
                ]),
            ]),
        )
    }),
    ("rubi-1.1.3.3-28", |x| {
        ratio(
            Expr::integer(1),
            Expr::mul([
                raise(
                    Expr::add([
                        Expr::integer(1),
                        Expr::mul([Expr::integer(9), raise(x.clone(), Expr::integer(2))?]),
                    ]),
                    rational(1, 3),
                )?,
                Expr::add([
                    Expr::integer(-8),
                    Expr::mul([Expr::integer(-8), raise(x.clone(), Expr::integer(2))?]),
                ]),
            ]),
        )
    }),
    ("rubi-1.1.3.3-29", |x| {
        ratio(
            Expr::integer(1),
            Expr::mul([
                raise(
                    Expr::add([
                        Expr::integer(4),
                        Expr::mul([Expr::integer(-4), raise(x.clone(), Expr::integer(2))?]),
                    ]),
                    rational(1, 3),
                )?,
                Expr::add([
                    Expr::integer(-6),
                    Expr::mul([rational(2, 3), raise(x.clone(), Expr::integer(2))?]),
                ]),
            ]),
        )
    }),
    ("rubi-1.1.3.3-31", |x| {
        ratio(
            Expr::integer(1),
            Expr::mul([
                raise(
                    Expr::add([
                        Expr::integer(4),
                        Expr::mul([Expr::integer(6), raise(x.clone(), Expr::integer(2))?]),
                    ]),
                    rational(1, 4),
                )?,
                Expr::add([
                    Expr::integer(8),
                    Expr::mul([Expr::integer(6), raise(x.clone(), Expr::integer(2))?]),
                ]),
            ]),
        )
    }),
    ("rubi-1.1.3.3-40", |x| {
        Some(Expr::mul([
            raise(
                Expr::add([
                    Expr::integer(-6),
                    Expr::mul([Expr::integer(6), raise(x.clone(), Expr::integer(4))?]),
                ]),
                rational(1, 2),
            )?,
            raise(
                Expr::add([
                    Expr::integer(6),
                    Expr::mul([Expr::integer(6), raise(x.clone(), Expr::integer(4))?]),
                ]),
                Expr::integer(-1),
            )?,
        ]))
    }),
];
