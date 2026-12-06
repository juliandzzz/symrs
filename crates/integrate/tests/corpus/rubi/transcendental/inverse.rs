use super::*;

pub(super) fn append_cases(x: &Expr, cases: &mut Vec<(String, Expr)>) {
    arctangent_polynomials(x, cases);
    inverse_powers(x, cases);
    inverse_polynomials(x, cases);
    inverse_chain_powers(x, cases);
}

fn arctangent_polynomials(x: &Expr, cases: &mut Vec<(String, Expr)>) {
    let atan = |offset: i64, slope_num: i64, slope_den: i64| {
        call(
            "ArcTan",
            &affine(x, integer(offset), rational(slope_num, slope_den)),
        )
    };
    push(
        cases,
        "rubi-5 arctan polynomial: (1+2x)atan(x)",
        product([affine(x, integer(1), integer(2)), atan(0, 1, 1)]),
    );
    push(
        cases,
        "rubi-5 arctan polynomial: (2+3x)^2 atan(1+x)",
        product([power(&affine(x, integer(2), integer(3)), 2), atan(1, 1, 1)]),
    );
    push(
        cases,
        "rubi-5 arctan polynomial: (1-x)^3 atan(2x)",
        product([power(&affine(x, integer(1), integer(-1)), 3), atan(0, 2, 1)]),
    );
    push(
        cases,
        "rubi-5 arctan polynomial: (3+5x)^4 atan(1+2x)",
        product([power(&affine(x, integer(3), integer(5)), 4), atan(1, 2, 1)]),
    );
    push(
        cases,
        "rubi-5 arctan polynomial: (2+x/2)^5 atan(3-x)",
        product([
            power(&affine(x, integer(2), rational(1, 2)), 5),
            atan(3, -1, 1),
        ]),
    );
    push(
        cases,
        "rubi-5 arctan polynomial: (1-2x)^2 atan(x/2)",
        product([power(&affine(x, integer(1), integer(-2)), 2), atan(0, 1, 2)]),
    );
    push(
        cases,
        "rubi-5 arctan polynomial: (3-x)^4 atan(2+x)",
        product([power(&affine(x, integer(3), integer(-1)), 4), atan(2, 1, 1)]),
    );
    push(
        cases,
        "rubi-5 arctan polynomial: (2+5x)^3 atan(3x)",
        product([power(&affine(x, integer(2), integer(5)), 3), atan(0, 3, 1)]),
    );
    push(
        cases,
        "rubi-5 arctan polynomial: (1+x/3)^6 atan(1-x)",
        product([
            power(&affine(x, integer(1), rational(1, 3)), 6),
            atan(1, -1, 1),
        ]),
    );
    push(
        cases,
        "rubi-5 arctan polynomial: (4+7x)^2 atan(2+x/2)",
        product([power(&affine(x, integer(4), integer(7)), 2), atan(2, 1, 2)]),
    );
    push(
        cases,
        "rubi-5 arctan polynomial: (1-3x)^5 atan(x-2)",
        product([
            power(&affine(x, integer(1), integer(-3)), 5),
            atan(-2, 1, 1),
        ]),
    );
    push(
        cases,
        "rubi-5 arctan polynomial: (2+3x)atan(4x)",
        product([affine(x, integer(2), integer(3)), atan(0, 4, 1)]),
    );
    push(
        cases,
        "rubi-5 arctan polynomial: (1+2x)^3 atan(2+3x)",
        product([power(&affine(x, integer(1), integer(2)), 3), atan(2, 3, 1)]),
    );
    push(
        cases,
        "rubi-5 arctan polynomial: (3+2x)^4 atan(1-x/2)",
        product([power(&affine(x, integer(3), integer(2)), 4), atan(1, -1, 2)]),
    );
}

fn inverse_powers(x: &Expr, cases: &mut Vec<(String, Expr)>) {
    let arcsin = |offset_num: i64, offset_den: i64, slope_num: i64, slope_den: i64| {
        call(
            "ArcSin",
            &affine(
                x,
                rational(offset_num, offset_den),
                rational(slope_num, slope_den),
            ),
        )
    };
    let arccos = |offset_num: i64, offset_den: i64, slope_num: i64, slope_den: i64| {
        call(
            "ArcCos",
            &affine(
                x,
                rational(offset_num, offset_den),
                rational(slope_num, slope_den),
            ),
        )
    };
    push(
        cases,
        "rubi-5 arcsin power: arcsin(x/20)",
        arcsin(0, 1, 1, 20),
    );
    push(
        cases,
        "rubi-5 arcsin power: arcsin(x/20)^2",
        power(&arcsin(0, 1, 1, 20), 2),
    );
    push(
        cases,
        "rubi-5 arcsin power: arcsin(x/20)^3",
        power(&arcsin(0, 1, 1, 20), 3),
    );
    push(
        cases,
        "rubi-5 arcsin power: arcsin(x/16)^4",
        power(&arcsin(0, 1, 1, 16), 4),
    );
    push(
        cases,
        "rubi-5 arcsin power: arcsin(1/2+x/40)^2",
        power(&arcsin(1, 2, 1, 40), 2),
    );
    push(
        cases,
        "rubi-5 arcsin power: arcsin(1/3+x/50)^3",
        power(&arcsin(1, 3, 1, 50), 3),
    );
    push(
        cases,
        "rubi-5 arcsin power: arcsin(-1/2+x/30)^4",
        power(&arcsin(-1, 2, 1, 30), 4),
    );
    push(
        cases,
        "rubi-5 arcsin power: arcsin(1/4+x/60)^5",
        power(&arcsin(1, 4, 1, 60), 5),
    );
    push(
        cases,
        "rubi-5 arcsin power: arcsin(x/10)^6",
        power(&arcsin(0, 1, 1, 10), 6),
    );
    push(
        cases,
        "rubi-5 arccos power: arccos(x/20)",
        arccos(0, 1, 1, 20),
    );
    push(
        cases,
        "rubi-5 arccos power: arccos(x/20)^2",
        power(&arccos(0, 1, 1, 20), 2),
    );
    push(
        cases,
        "rubi-5 arccos power: arccos(x/20)^3",
        power(&arccos(0, 1, 1, 20), 3),
    );
    push(
        cases,
        "rubi-5 arccos power: arccos(x/16)^4",
        power(&arccos(0, 1, 1, 16), 4),
    );
    push(
        cases,
        "rubi-5 arccos power: arccos(1/2+x/40)^2",
        power(&arccos(1, 2, 1, 40), 2),
    );
    push(
        cases,
        "rubi-5 arccos power: arccos(1/3+x/50)^3",
        power(&arccos(1, 3, 1, 50), 3),
    );
    push(
        cases,
        "rubi-5 arccos power: arccos(-1/2+x/30)^4",
        power(&arccos(-1, 2, 1, 30), 4),
    );
    push(
        cases,
        "rubi-5 arccos power: arccos(1/4+x/60)^5",
        power(&arccos(1, 4, 1, 60), 5),
    );
}

fn inverse_polynomials(x: &Expr, cases: &mut Vec<(String, Expr)>) {
    let arcsin = |offset_num: i64, offset_den: i64, slope_num: i64, slope_den: i64| {
        call(
            "ArcSin",
            &affine(
                x,
                rational(offset_num, offset_den),
                rational(slope_num, slope_den),
            ),
        )
    };
    let arccos = |offset_num: i64, offset_den: i64, slope_num: i64, slope_den: i64| {
        call(
            "ArcCos",
            &affine(
                x,
                rational(offset_num, offset_den),
                rational(slope_num, slope_den),
            ),
        )
    };
    push(
        cases,
        "rubi-5 arcsin polynomial: (1+2x)arcsin(x/20)",
        product([affine(x, integer(1), integer(2)), arcsin(0, 1, 1, 20)]),
    );
    push(
        cases,
        "rubi-5 arcsin polynomial: (2+3x)^2 arcsin(x/20)",
        product([
            power(&affine(x, integer(2), integer(3)), 2),
            arcsin(0, 1, 1, 20),
        ]),
    );
    push(
        cases,
        "rubi-5 arcsin polynomial: (1-x)^3 arcsin(1/2+x/40)",
        product([
            power(&affine(x, integer(1), integer(-1)), 3),
            arcsin(1, 2, 1, 40),
        ]),
    );
    push(
        cases,
        "rubi-5 arcsin polynomial: (3+5x)^4 arcsin(x/16)",
        product([
            power(&affine(x, integer(3), integer(5)), 4),
            arcsin(0, 1, 1, 16),
        ]),
    );
    push(
        cases,
        "rubi-5 arcsin polynomial: (2+x/2)^5 arcsin(1/3+x/50)",
        product([
            power(&affine(x, integer(2), rational(1, 2)), 5),
            arcsin(1, 3, 1, 50),
        ]),
    );
    push(
        cases,
        "rubi-5 arcsin polynomial: (1-2x)^2 arcsin(-1/2+x/30)",
        product([
            power(&affine(x, integer(1), integer(-2)), 2),
            arcsin(-1, 2, 1, 30),
        ]),
    );
    push(
        cases,
        "rubi-5 arcsin polynomial: (3-x)^3 arcsin(1/4+x/60)",
        product([
            power(&affine(x, integer(3), integer(-1)), 3),
            arcsin(1, 4, 1, 60),
        ]),
    );
    push(
        cases,
        "rubi-5 arccos polynomial: (1+2x)arccos(x/20)",
        product([affine(x, integer(1), integer(2)), arccos(0, 1, 1, 20)]),
    );
    push(
        cases,
        "rubi-5 arccos polynomial: (2+3x)^2 arccos(x/20)",
        product([
            power(&affine(x, integer(2), integer(3)), 2),
            arccos(0, 1, 1, 20),
        ]),
    );
    push(
        cases,
        "rubi-5 arccos polynomial: (1-x)^3 arccos(1/2+x/40)",
        product([
            power(&affine(x, integer(1), integer(-1)), 3),
            arccos(1, 2, 1, 40),
        ]),
    );
    push(
        cases,
        "rubi-5 arccos polynomial: (3+5x)^4 arccos(x/16)",
        product([
            power(&affine(x, integer(3), integer(5)), 4),
            arccos(0, 1, 1, 16),
        ]),
    );
    push(
        cases,
        "rubi-5 arccos polynomial: (2+x/2)^5 arccos(1/3+x/50)",
        product([
            power(&affine(x, integer(2), rational(1, 2)), 5),
            arccos(1, 3, 1, 50),
        ]),
    );
    push(
        cases,
        "rubi-5 arccos polynomial: (1-2x)^2 arccos(-1/2+x/30)",
        product([
            power(&affine(x, integer(1), integer(-2)), 2),
            arccos(-1, 2, 1, 30),
        ]),
    );
    push(
        cases,
        "rubi-5 arccos polynomial: (3-x)^3 arccos(1/4+x/60)",
        product([
            power(&affine(x, integer(3), integer(-1)), 3),
            arccos(1, 4, 1, 60),
        ]),
    );
}

fn inverse_chain_powers(x: &Expr, cases: &mut Vec<(String, Expr)>) {
    let arcsin = |offset_num: i64, offset_den: i64, slope_num: i64, slope_den: i64| {
        call(
            "ArcSin",
            &affine(
                x,
                rational(offset_num, offset_den),
                rational(slope_num, slope_den),
            ),
        )
    };
    let arccos = |offset_num: i64, offset_den: i64, slope_num: i64, slope_den: i64| {
        call(
            "ArcCos",
            &affine(
                x,
                rational(offset_num, offset_den),
                rational(slope_num, slope_den),
            ),
        )
    };
    let radicand = |constant_num: i64, constant_den: i64, slope_num: i64, slope_den: i64| {
        let constant = rational(constant_num, constant_den);
        let coefficient = Expr::mul([
            neg(constant.clone()),
            rational(slope_num * slope_num, slope_den * slope_den),
        ]);
        sum([constant, product([coefficient, power(x, 2)])])
    };
    push(
        cases,
        "rubi-5 inverse chain: (5+2arcsin(2x))^2/sqrt(3-12x^2)",
        product([
            power(
                &sum([integer(5), product([integer(2), arcsin(0, 1, 2, 1)])]),
                2,
            ),
            rational_power(&radicand(3, 1, 2, 1), -1, 2),
        ]),
    );
    push(
        cases,
        "rubi-5 inverse chain: (5+2arcsin(2x))^3/sqrt(3-12x^2)",
        product([
            power(
                &sum([integer(5), product([integer(2), arcsin(0, 1, 2, 1)])]),
                3,
            ),
            rational_power(&radicand(3, 1, 2, 1), -1, 2),
        ]),
    );
    push(
        cases,
        "rubi-5 inverse chain: (5+2arcsin(2x))^-2/sqrt(3-12x^2)",
        product([
            power(
                &sum([integer(5), product([integer(2), arcsin(0, 1, 2, 1)])]),
                -2,
            ),
            rational_power(&radicand(3, 1, 2, 1), -1, 2),
        ]),
    );
    push(
        cases,
        "rubi-5 inverse chain: (1+arcsin(x/10))^-1/sqrt(1-x^2/100)",
        product([
            power(&sum([integer(1), arcsin(0, 1, 1, 10)]), -1),
            rational_power(&radicand(1, 1, 1, 10), -1, 2),
        ]),
    );
    push(
        cases,
        "rubi-5 inverse chain: (2+3arccos(x/8))^2/sqrt(1-x^2/64)",
        product([
            power(
                &sum([integer(2), product([integer(3), arccos(0, 1, 1, 8)])]),
                2,
            ),
            rational_power(&radicand(1, 1, 1, 8), -1, 2),
        ]),
    );
    push(
        cases,
        "rubi-5 inverse chain: (4-arccos(x/12))^-2/sqrt(1-x^2/144)",
        product([
            power(&sum([integer(4), neg(arccos(0, 1, 1, 12))]), -2),
            rational_power(&radicand(1, 1, 1, 12), -1, 2),
        ]),
    );
    push(
        cases,
        "rubi-5 inverse chain: (1+2arcsin(x/6))^4/sqrt(2-x^2/18)",
        product([
            power(
                &sum([integer(1), product([integer(2), arcsin(0, 1, 1, 6)])]),
                4,
            ),
            rational_power(&radicand(2, 1, 1, 6), -1, 2),
        ]),
    );
    push(
        cases,
        "rubi-5 inverse chain: (3-2arccos(x/5))^3/sqrt(4-4x^2/25)",
        product([
            power(
                &sum([integer(3), neg(product([integer(2), arccos(0, 1, 1, 5)]))]),
                3,
            ),
            rational_power(&radicand(4, 1, 1, 5), -1, 2),
        ]),
    );
}
