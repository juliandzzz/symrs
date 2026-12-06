use super::*;

pub(super) const CASES: &[Witness] = &[
    ("rubi-1.1.3.4-9", |x| {
        ratio(
            raise(x.clone(), Expr::integer(2))?,
            Expr::mul([
                raise(
                    Expr::add([
                        Expr::integer(4),
                        Expr::mul([Expr::integer(8), raise(x.clone(), Expr::integer(2))?]),
                    ]),
                    rational(3, 4),
                )?,
                Expr::add([
                    Expr::integer(1),
                    Expr::mul([Expr::integer(1), raise(x.clone(), Expr::integer(2))?]),
                ]),
            ]),
        )
    }),
    ("rubi-1.1.3.4-17", |x| {
        Some(Expr::mul([
            raise(Expr::mul([Expr::integer(-9), x.clone()]), rational(1, 2))?,
            raise(
                Expr::add([
                    Expr::integer(9),
                    Expr::mul([Expr::integer(-4), raise(x.clone(), rational(-5, 2))?]),
                ]),
                rational(-1, 2),
            )?,
            Expr::add([
                Expr::integer(-9),
                Expr::mul([rational(2, 3), raise(x.clone(), rational(-5, 2))?]),
            ]),
        ]))
    }),
    ("rubi-1.1.4.1-4", |x| {
        raise(
            Expr::add([
                Expr::mul([Expr::integer(6), raise(x.clone(), Expr::integer(3))?]),
                Expr::mul([Expr::integer(-4), raise(x.clone(), rational(-1, 2))?]),
            ]),
            rational(-3, 2),
        )
    }),
    ("rubi-1.1.4.2-5", |x| {
        Some(Expr::mul([
            raise(Expr::mul([Expr::integer(9), x.clone()]), rational(-1, 2))?,
            raise(
                Expr::add([
                    Expr::mul([Expr::integer(8), raise(x.clone(), rational(1, 4))?]),
                    Expr::mul([rational(2, 3), raise(x.clone(), rational(1, 2))?]),
                ]),
                rational(-3, 2),
            )?,
        ]))
    }),
    ("rubi-1.2.1.2-74", |x| {
        ratio(
            Expr::integer(1),
            Expr::mul([
                Expr::add([rational(1, 2), Expr::mul([rational(1, 2), x.clone()])]),
                raise(
                    Expr::add([
                        Expr::integer(-1),
                        Expr::mul([Expr::integer(2), raise(x.clone(), Expr::integer(2))?]),
                    ]),
                    rational(1, 4),
                )?,
            ]),
        )
    }),
    ("rubi-1.2.1.3-4", |x| {
        Some(Expr::mul([
            raise(Expr::mul([Expr::integer(-2), x.clone()]), Expr::integer(-2))?,
            Expr::add([Expr::integer(-3), Expr::mul([rational(-1, 2), x.clone()])]),
            raise(
                Expr::add([
                    Expr::mul([Expr::integer(2), x.clone()]),
                    Expr::mul([rational(1, 2), raise(x.clone(), Expr::integer(2))?]),
                ]),
                rational(-1, 2),
            )?,
        ]))
    }),
    ("rubi-1.2.2.3-5", |x| {
        Some(Expr::mul([
            Expr::add([
                rational(-1, 2),
                Expr::mul([Expr::integer(-5), raise(x.clone(), Expr::integer(2))?]),
            ]),
            raise(
                Expr::add([
                    Expr::mul([Expr::integer(2), raise(x.clone(), Expr::integer(2))?]),
                    Expr::mul([Expr::integer(5), raise(x.clone(), Expr::integer(4))?]),
                ]),
                rational(-1, 4),
            )?,
        ]))
    }),
];
