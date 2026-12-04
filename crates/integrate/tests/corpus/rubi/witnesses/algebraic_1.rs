use super::*;

pub(super) const CASES: &[Witness] = &[
    ("rubi-1.1.1.3-5", |x| {
        Some(Expr::mul([
            Expr::add([Expr::integer(-8), Expr::mul([rational(-2, 3), x.clone()])]),
            raise(
                Expr::add([Expr::integer(8), Expr::mul([rational(1, 2), x.clone()])]),
                rational(-1, 3),
            )?,
            raise(
                Expr::add([Expr::integer(-9), Expr::mul([Expr::integer(-1), x.clone()])]),
                rational(-1, 2),
            )?,
        ]))
    }),
    ("rubi-1.1.2.2-35", |x| {
        Some(Expr::mul([
            raise(Expr::mul([Expr::integer(6), x.clone()]), Expr::integer(-2))?,
            raise(
                Expr::add([
                    Expr::integer(4),
                    Expr::mul([Expr::integer(9), raise(x.clone(), Expr::integer(2))?]),
                ]),
                rational(-1, 2),
            )?,
        ]))
    }),
    ("rubi-1.1.2.3-174", |x| {
        ratio(
            Expr::integer(1),
            Expr::mul([
                raise(
                    Expr::add([
                        Expr::integer(-6),
                        Expr::mul([Expr::integer(-6), raise(x.clone(), Expr::integer(2))?]),
                    ]),
                    rational(1, 3),
                )?,
                Expr::add([
                    Expr::integer(-3),
                    Expr::mul([Expr::integer(1), raise(x.clone(), Expr::integer(2))?]),
                ]),
            ]),
        )
    }),
    ("rubi-1.1.2.3-184", |x| {
        ratio(
            Expr::integer(1),
            Expr::mul([
                raise(
                    Expr::add([
                        Expr::integer(-1),
                        Expr::mul([Expr::integer(3), raise(x.clone(), Expr::integer(2))?]),
                    ]),
                    rational(1, 3),
                )?,
                Expr::add([
                    Expr::integer(-5),
                    Expr::mul([Expr::integer(-5), raise(x.clone(), Expr::integer(2))?]),
                ]),
            ]),
        )
    }),
    ("rubi-1.1.2.3-194", |x| {
        ratio(
            Expr::integer(1),
            Expr::mul([
                raise(
                    Expr::add([
                        rational(-2, 3),
                        Expr::mul([Expr::integer(-8), raise(x.clone(), Expr::integer(2))?]),
                    ]),
                    rational(1, 3),
                )?,
                Expr::add([
                    Expr::integer(6),
                    Expr::mul([Expr::integer(8), raise(x.clone(), Expr::integer(2))?]),
                ]),
            ]),
        )
    }),
    ("rubi-1.1.2.3-203", |x| {
        ratio(
            Expr::integer(1),
            Expr::mul([
                raise(
                    Expr::add([
                        rational(-2, 3),
                        Expr::mul([Expr::integer(6), raise(x.clone(), Expr::integer(2))?]),
                    ]),
                    rational(1, 3),
                )?,
                Expr::add([
                    Expr::integer(-9),
                    Expr::mul([Expr::integer(9), raise(x.clone(), Expr::integer(2))?]),
                ]),
            ]),
        )
    }),
    ("rubi-1.1.2.3-212", |x| {
        ratio(
            Expr::integer(1),
            Expr::mul([
                raise(
                    Expr::add([
                        Expr::integer(8),
                        Expr::mul([Expr::integer(2), raise(x.clone(), Expr::integer(2))?]),
                    ]),
                    rational(1, 4),
                )?,
                Expr::add([
                    Expr::integer(8),
                    Expr::mul([Expr::integer(1), raise(x.clone(), Expr::integer(2))?]),
                ]),
            ]),
        )
    }),
    ("rubi-1.1.2.4-29", |x| {
        Some(Expr::mul([
            raise(x.clone(), Expr::integer(3))?,
            raise(
                Expr::add([
                    Expr::integer(-8),
                    Expr::mul([Expr::integer(1), raise(x.clone(), Expr::integer(2))?]),
                ]),
                rational(-5, 2),
            )?,
            raise(
                Expr::add([
                    Expr::integer(-4),
                    Expr::mul([rational(-1, 2), raise(x.clone(), Expr::integer(2))?]),
                ]),
                rational(-5, 2),
            )?,
        ]))
    }),
    ("rubi-1.1.2.4-119", |x| {
        ratio(
            raise(x.clone(), Expr::integer(2))?,
            Expr::mul([
                raise(
                    Expr::add([
                        Expr::integer(6),
                        Expr::mul([Expr::integer(8), raise(x.clone(), Expr::integer(2))?]),
                    ]),
                    rational(3, 4),
                )?,
                Expr::add([
                    Expr::integer(6),
                    Expr::mul([Expr::integer(4), raise(x.clone(), Expr::integer(2))?]),
                ]),
            ]),
        )
    }),
    ("rubi-1.1.2.4-157", |x| {
        Some(Expr::mul([
            raise(Expr::mul([rational(-1, 2), x.clone()]), rational(1, 3))?,
            raise(
                Expr::add([
                    Expr::integer(-8),
                    Expr::mul([Expr::integer(-6), raise(x.clone(), Expr::integer(2))?]),
                ]),
                Expr::integer(-3),
            )?,
            Expr::add([
                Expr::integer(6),
                Expr::mul([Expr::integer(-9), raise(x.clone(), Expr::integer(2))?]),
            ]),
        ]))
    }),
];
