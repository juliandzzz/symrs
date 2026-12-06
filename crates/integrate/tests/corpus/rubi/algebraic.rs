//! Curated RUBI chapter 1 algebraic corpus.
//!
//! Each case is expected to be solved (and verified) by a `rubi-1-curated-*`
//! descriptor before any generic fallback. Upstream anchors: RUBI 1.1.1.2,
//! 1.1.1.5, 1.1.2.3, 1.2.1.4, 1.2.2.1, and 1.2.2.3.
//!
//! Expected new-rule coverage (case counts):
//! | rule | cases |
//! | --- | --- |
//! | `rubi-1-curated-affine-pair-sum-minus-two` | 6 |
//! | `rubi-1-curated-affine-pair-proportional` | 6 |
//! | `rubi-1-curated-affine-pair-reciprocal-even` | 4 |
//! | `rubi-1-curated-affine-pair-half-integer-substitution` | 8 |
//! | `rubi-1-curated-integer-power-expansion` | 12 |
//! | `rubi-1-curated-affine-pair-degree-reduction` | 6 |
//! | `rubi-1-curated-polynomial-affine-shift` | 8 |
//! | `rubi-1-curated-odd-polynomial-quadratic-binomial` | 5 |
//! | `rubi-1-curated-quadratic-binomial-pair-proportional` | 5 |
//! | `rubi-1-curated-quadratic-binomial-pair-reciprocal-even` | 4 |
//! | `rubi-1-curated-quadratic-binomial-pair-degree-reduction` | 5 |
//! | `rubi-1-curated-quadratic-pair-negative-sum-reduction` | 5 |
//! | `rubi-1-curated-quadratic-pair-negative-sum-closed` | 4 |
//! | `rubi-1-curated-quadratic-trinomial-pair-proportional` | 4 |
//! | `rubi-1-curated-quadratic-trinomial-perfect-square-pair` | 4 |
//! | `rubi-1-curated-quadratic-trinomial-pair-degree-reduction` | 4 |
//! | `rubi-1-curated-quartic-trinomial-pair-proportional` | 4 |
//! | `rubi-1-curated-quartic-perfect-square-pair` | 4 |
//! | `rubi-1-curated-quartic-factor-pair` | 5 |
//! | `rubi-1-curated-quartic-derivative-substitution` | 5 |

use num_rational::BigRational;
use symrs_core::Expr;

pub(super) fn cases() -> Vec<(String, Expr)> {
    let x = Expr::symbol("x");
    let mut cases = Vec::new();
    affine_pairs(&x, &mut cases);
    polynomial_affine(&x, &mut cases);
    quadratic_products(&x, &mut cases);
    quartic_products(&x, &mut cases);
    cases
}

fn affine_pairs(x: &Expr, cases: &mut Vec<(String, Expr)>) {
    let sum_minus_two = [
        ((1, 2), (2, 3), (-3, 2), (-1, 2)),
        ((2, 3), (1, 4), (-5, 2), (1, 2)),
        ((1, -1), (3, 2), (-4, 3), (-2, 3)),
        ((3, 2), (1, -1), (-7, 3), (1, 3)),
        ((2, 1), (4, 3), (-5, 4), (-3, 4)),
        ((1, 3), (2, 1), (-9, 5), (-1, 5)),
    ];
    for (index, ((a, b), (c, d), (mn, md), (nn, nd))) in sum_minus_two.into_iter().enumerate() {
        let u = affine(x, a, b);
        let v = affine(x, c, d);
        push(
            cases,
            format!(
                "affine pair with exponents summing to minus two {}",
                index + 1
            ),
            Expr::mul([p(&u, mn, md), p(&v, nn, nd)]),
        );
    }
    let proportional = [
        ((1, 2), (3, 6), (1, 2), (-3, 2)),
        ((2, 3), (4, 6), (-1, 2), (3, 2)),
        ((1, -1), (2, -2), (3, 2), (-1, 2)),
        ((3, 2), (9, 6), (-5, 2), (-1, 2)),
        ((1, 4), (3, 12), (-7, 3), (1, 3)),
        ((2, 5), (6, 15), (2, 3), (-5, 3)),
    ];
    for (index, ((a, b), (c, d), (mn, md), (nn, nd))) in proportional.into_iter().enumerate() {
        let u = affine(x, a, b);
        let v = affine(x, c, d);
        push(
            cases,
            format!("proportional affine pair {}", index + 1),
            Expr::mul([p(&u, mn, md), p(&v, nn, nd)]),
        );
    }
    let reciprocal = [
        ((1, 2), (3, -6), -2),
        ((2, 3), (4, -6), 2),
        ((1, -1), (2, 2), -3),
        ((3, 2), (6, -4), 4),
    ];
    for (index, ((a, b), (c, d), exponent)) in reciprocal.into_iter().enumerate() {
        let u = affine(x, a, b);
        let v = affine(x, c, d);
        push(
            cases,
            format!("reciprocal affine pair with equal powers {}", index + 1),
            Expr::mul([ip(&u, exponent), ip(&v, exponent)]),
        );
    }
    let half_integer = [
        ((1, 2), (3, 4), (-1, 2), (-1, 2)),
        ((1, 2), (3, 4), (1, 2), (-3, 2)),
        ((1, 2), (3, 4), (3, 2), (-5, 2)),
        ((1, 2), (3, 4), (5, 2), (-7, 2)),
        ((1, 2), (3, 4), (-3, 2), (1, 2)),
        ((1, 2), (3, 4), (-1, 2), (1, 2)),
        ((2, 3), (4, 5), (-1, 2), (-1, 2)),
        ((1, 3), (2, 5), (1, 2), (-3, 2)),
    ];
    for (index, ((a, b), (c, d), (mn, md), (nn, nd))) in half_integer.into_iter().enumerate() {
        let u = affine(x, a, b);
        let v = affine(x, c, d);
        push(
            cases,
            format!("half-integer affine pair {}", index + 1),
            Expr::mul([p(&u, mn, md), p(&v, nn, nd)]),
        );
    }
    let reduction = [
        ((1, 2), (3, 4), (-3, 2), (5, 2), vec![1, 3, 1]),
        ((2, 3), (1, 4), (1, 2), (-3, 2), vec![5, -2, 1]),
        ((1, 2), (3, 4), (3, 2), (-5, 2), vec![1, 2, 0, 1]),
        ((2, 5), (1, 3), (-1, 2), (-1, 2), vec![2, -3, 1]),
        ((1, 2), (3, 4), (5, 2), (-7, 2), vec![1, 0, 1]),
        ((3, 2), (5, 4), (-1, 2), (3, 2), vec![7, 2]),
    ];
    for (index, ((a, b), (c, d), (mn, md), (nn, nd), polynomial)) in
        reduction.into_iter().enumerate()
    {
        let u = affine(x, a, b);
        let v = affine(x, c, d);
        push(
            cases,
            format!("polynomial times an affine pair {}", index + 1),
            Expr::mul([
                p(&u, mn, md),
                p(&v, nn, nd),
                polynomial_expr(x, &polynomial),
            ]),
        );
    }
    let shift = [
        ((1, 2), (-3, 2), vec![5, 3, 1]),
        ((1, 2), (1, 2), vec![1, -2, 0, 1]),
        ((2, 3), (-1, 2), vec![4, 2, 1]),
        ((3, 2), (3, 2), vec![1, 1, 2, 0, 0, 0]),
        ((1, 4), (-5, 2), vec![2, -3, 1]),
        ((2, 5), (5, 2), vec![1, 0, 1, 1]),
        ((1, 3), (1, 3), vec![1, 0, 1]),
        ((1, 1), (-4, 3), vec![3, 2, 1]),
    ];
    for (index, ((a, b), (pn, pd), polynomial)) in shift.into_iter().enumerate() {
        let u = affine(x, a, b);
        push(
            cases,
            format!("polynomial times one affine power {}", index + 1),
            Expr::mul([p(&u, pn, pd), polynomial_expr(x, &polynomial)]),
        );
    }
    push(
        cases,
        "square of a shifted affine times a cube".into(),
        Expr::mul([ip(&affine(x, 1, 1), 2), ip(&affine(x, 2, 1), 3)]),
    );
    push(
        cases,
        "cubic times a squared reflected affine".into(),
        Expr::mul([ip(&affine(x, 1, 2), 3), ip(&affine(x, 3, -1), 2)]),
    );
    push(
        cases,
        "quartic power times a squared affine".into(),
        Expr::mul([ip(&affine(x, 2, 3), 4), ip(&affine(x, 1, 1), 2)]),
    );
    push(
        cases,
        "three affine powers with unit offsets".into(),
        Expr::mul([
            ip(&affine(x, 1, 1), 2),
            ip(&affine(x, 2, 1), 3),
            affine(x, 3, 1),
        ]),
    );
    push(
        cases,
        "three affine powers with mixed slopes".into(),
        Expr::mul([
            ip(&affine(x, 1, 2), 2),
            ip(&affine(x, 2, 3), 2),
            ip(&affine(x, 4, 1), 3),
        ]),
    );
    push(
        cases,
        "three affine powers including a reflection".into(),
        Expr::mul([
            ip(&affine(x, 3, 1), 2),
            ip(&affine(x, 2, 2), 3),
            ip(&affine(x, 1, -1), 2),
        ]),
    );
    push(
        cases,
        "squared quadratic binomial times a cubed one".into(),
        Expr::mul([ip(&qb(x, 1, 1), 2), ip(&qb(x, 2, 3), 3)]),
    );
    push(
        cases,
        "two squared quadratic binomials".into(),
        Expr::mul([ip(&qb(x, 2, 2), 2), ip(&qb(x, 1, -1), 2)]),
    );
    push(
        cases,
        "two squared quadratic trinomials".into(),
        Expr::mul([ip(&qt(x, 1, 1, 1), 2), ip(&qt(x, 2, 3, 1), 2)]),
    );
    push(
        cases,
        "quadratic trinomials with negative linear terms".into(),
        Expr::mul([ip(&qt(x, 2, 2, 3), 2), ip(&qt(x, 1, -1, 1), 2)]),
    );
    push(
        cases,
        "square of an even quartic trinomial times a quadratic".into(),
        Expr::mul([ip(&q4(x, 1, 1, 1), 2), qb(x, 2, 1)]),
    );
    push(
        cases,
        "two squared even quartic trinomials".into(),
        Expr::mul([ip(&q4(x, 1, 1, 1), 2), ip(&q4(x, 2, 2, 3), 2)]),
    );
}

fn polynomial_affine(x: &Expr, cases: &mut Vec<(String, Expr)>) {
    let odd = [
        ((1, 1), (1, 2), vec![0, 1, 0, 3, 0, 5]),
        ((1, 2), (-3, 2), vec![0, 1, 0, 2, 0, 3]),
        ((2, 1), (1, 2), vec![0, 2, 0, 3, 0, 1]),
        ((1, 3), (-5, 2), vec![0, 1, 0, -2, 0, 4]),
        ((1, 1), (3, 2), vec![0, 1, 0, 2, 0, 3, 0, 4]),
    ];
    for (index, ((a, b), (pn, pd), polynomial)) in odd.into_iter().enumerate() {
        let base = qb(x, a, b);
        push(
            cases,
            format!(
                "odd polynomial times a quadratic binomial power {}",
                index + 1
            ),
            Expr::mul([p(&base, pn, pd), polynomial_expr(x, &polynomial)]),
        );
    }
}

fn quadratic_products(x: &Expr, cases: &mut Vec<(String, Expr)>) {
    let proportional = [
        ((1, 1), (2, 2), (-3, 2), (1, 2)),
        ((2, 3), (4, 6), (1, 2), (-3, 2)),
        ((1, 2), (3, 6), (3, 2), (-5, 2)),
        ((1, -1), (2, -2), (-1, 2), (1, 2)),
        ((3, 2), (6, 4), (-5, 2), (3, 2)),
    ];
    for (index, ((a, b), (c, d), (pn, pd), (qn, qd))) in proportional.into_iter().enumerate() {
        push(
            cases,
            format!("proportional quadratic binomial pair {}", index + 1),
            Expr::mul([p(&qb(x, a, b), pn, pd), p(&qb(x, c, d), qn, qd)]),
        );
    }
    let reciprocal = [
        ((1, 1), (1, -1)),
        ((1, 2), (3, -6)),
        ((2, 3), (4, -6)),
        ((3, 1), (6, -2)),
    ];
    for (index, ((a, b), (c, d))) in reciprocal.into_iter().enumerate() {
        push(
            cases,
            format!("reciprocal quadratic binomial pair {}", index + 1),
            Expr::mul([ip(&qb(x, a, b), -1), ip(&qb(x, c, d), -1)]),
        );
    }
    let reduction = [
        ((1, 1), (-3, 2), (2, 1), 2),
        ((1, 1), (1, 2), (2, 1), 2),
        ((2, 1), (-5, 2), (1, 2), 2),
        ((1, -1), (-1, 2), (2, 3), 2),
        ((1, 1), (-5, 2), (3, 1), 2),
    ];
    for (index, ((a, b), (pn, pd), (c, d), exponent)) in reduction.into_iter().enumerate() {
        push(
            cases,
            format!(
                "quadratic binomial pair reduced through an integer power {}",
                index + 1
            ),
            Expr::mul([p(&qb(x, a, b), pn, pd), ip(&qb(x, c, d), exponent)]),
        );
    }
    let negative_sum = [
        ((1, 1), (-7, 2), (1, 2), 2),
        ((2, 1), (-7, 2), (1, 2), 2),
        ((1, 2), (-9, 2), (2, 3), 3),
        ((3, 1), (-11, 2), (2, 1), 4),
        ((1, 1), (-9, 2), (2, 3), 3),
    ];
    for (index, ((a, b), (pn, pd), (c, d), exponent)) in negative_sum.into_iter().enumerate() {
        push(
            cases,
            format!(
                "quadratic pair with exponents summing to minus three halves {}",
                index + 1
            ),
            Expr::mul([p(&qb(x, a, b), pn, pd), ip(&qb(x, c, d), exponent)]),
        );
    }
    let closed = [
        ((1, 2), (1, 1), (-2, 1), (-1, 2)),
        ((3, 2), (2, 1), (-3, 1), (1, 2)),
        ((5, 3), (2, 1), (-4, 1), (3, 2)),
        ((5, 2), (5, 1), (-2, 1), (-1, 2)),
    ];
    for (index, ((a, b), (c, d), (pn, pd), (qn, qd))) in closed.into_iter().enumerate() {
        push(
            cases,
            format!(
                "closed quadratic pair with exponents summing to minus five halves {}",
                index + 1
            ),
            Expr::mul([p(&qb(x, a, b), pn, pd), p(&qb(x, c, d), qn, qd)]),
        );
    }
    let trinomial_proportional = [
        ((1, 1, 1), (2, 2, 2), (-3, 2), (1, 2)),
        ((1, 2, 3), (2, 4, 6), (1, 2), (-3, 2)),
        ((2, 3, 1), (4, 6, 2), (3, 2), (-5, 2)),
        ((1, -1, 1), (3, -3, 3), (-1, 2), (1, 2)),
    ];
    for (index, ((a, b, c), (d, e, f), (pn, pd), (qn, qd))) in
        trinomial_proportional.into_iter().enumerate()
    {
        push(
            cases,
            format!("proportional quadratic trinomial pair {}", index + 1),
            Expr::mul([p(&qt(x, a, b, c), pn, pd), p(&qt(x, d, e, f), qn, qd)]),
        );
    }
    let trinomial_square = [
        ((1, 2, 1), -1, (4, 4, 1), -2),
        ((1, -2, 1), -2, (9, 6, 1), -1),
        ((4, 4, 1), -1, (1, 6, 9), -3),
        ((1, 4, 4), -3, (1, -4, 4), -1),
    ];
    for (index, ((a, b, c), pn, (d, e, f), qn)) in trinomial_square.into_iter().enumerate() {
        push(
            cases,
            format!("perfect-square quadratic trinomial pair {}", index + 1),
            Expr::mul([ip(&qt(x, a, b, c), pn), ip(&qt(x, d, e, f), qn)]),
        );
    }
    let trinomial_reduction = [
        ((1, 1, 1), (-3, 2), (2, 3, 1), 2),
        ((1, 2, 3), (1, 2), (2, 3, 1), 2),
        ((2, 1, 1), (-5, 2), (1, 2, 2), 2),
        ((1, -1, 1), (-1, 2), (3, 2, 1), 2),
    ];
    for (index, ((a, b, c), (pn, pd), (d, e, f), exponent)) in
        trinomial_reduction.into_iter().enumerate()
    {
        push(
            cases,
            format!(
                "quadratic trinomial pair with a powered second factor {}",
                index + 1
            ),
            Expr::mul([p(&qt(x, a, b, c), pn, pd), ip(&qt(x, d, e, f), exponent)]),
        );
    }
}

fn quartic_products(x: &Expr, cases: &mut Vec<(String, Expr)>) {
    let proportional = [
        ((1, 1, 1), (2, 2, 2), (1, 2), (1, 2)),
        ((2, 3, 1), (4, 6, 2), (1, 2), (1, 2)),
        ((1, 2, 3), (3, 6, 9), (1, 2), (-1, 2)),
        ((3, 1, 2), (6, 2, 4), (1, 2), (1, 2)),
    ];
    for (index, ((a, b, c), (d, e, f), (pn, pd), (qn, qd))) in proportional.into_iter().enumerate()
    {
        push(
            cases,
            format!("proportional quartic trinomial pair {}", index + 1),
            Expr::mul([p(&q4(x, a, b, c), pn, pd), p(&q4(x, d, e, f), qn, qd)]),
        );
    }
    let perfect_square = [
        ((1, 2, 1), 2, (2, 1), -2),
        ((1, -2, 1), -1, (2, 1), 2),
        ((4, 4, 1), 2, (1, 1), -2),
        ((9, 6, 1), 2, (2, 3), -2),
    ];
    for (index, ((a, b, c), pn, (d, e), qn)) in perfect_square.into_iter().enumerate() {
        push(
            cases,
            format!("perfect-square quartic trinomial pair {}", index + 1),
            Expr::mul([ip(&q4(x, a, b, c), pn), ip(&qb(x, d, e), qn)]),
        );
    }
    let factor = [
        ((1, 3, 2), (1, 1), (1, 2), (-1, 2)),
        ((1, 3, 2), (1, 1), (1, 2), (1, 2)),
        ((1, 3, 2), (1, 1), (-1, 2), (3, 2)),
        ((1, 3, 2), (1, 1), (3, 2), (-1, 2)),
        ((2, 7, 3), (2, 1), (1, 2), (-1, 2)),
    ];
    for (index, ((a, b, c), (d, e), (pn, pd), (qn, qd))) in factor.into_iter().enumerate() {
        push(
            cases,
            format!("factorable quartic trinomial pair {}", index + 1),
            Expr::mul([p(&q4(x, a, b, c), pn, pd), p(&qb(x, d, e), qn, qd)]),
        );
    }
    let derivative = [
        ((1, 1, 1), (1, 2)),
        ((2, 3, 4), (3, 2)),
        ((1, 2, 3), (-1, 2)),
        ((3, 1, 1), (-3, 2)),
        ((2, 1, 2), (-1, 1)),
    ];
    for (index, ((a, b, c), (pn, pd))) in derivative.into_iter().enumerate() {
        push(
            cases,
            format!("quartic trinomial times its derivative {}", index + 1),
            Expr::mul([p(&q4(x, a, b, c), pn, pd), quartic_derivative(x, b, c)]),
        );
    }
}

fn push(cases: &mut Vec<(String, Expr)>, name: String, expression: Expr) {
    cases.push((name, expression));
}

fn p(base: &Expr, numerator: i64, denominator: i64) -> Expr {
    Expr::pow_rational(
        base.clone(),
        BigRational::new(numerator.into(), denominator.into()),
    )
    .expect("valid corpus rational power")
}

fn ip(base: &Expr, exponent: i64) -> Expr {
    Expr::pow(base.clone(), exponent).expect("valid corpus integer power")
}

fn affine(x: &Expr, offset: i64, slope: i64) -> Expr {
    Expr::add([
        Expr::integer(offset),
        Expr::mul([Expr::integer(slope), x.clone()]),
    ])
}

fn qb(x: &Expr, constant: i64, square: i64) -> Expr {
    Expr::add([
        Expr::integer(constant),
        Expr::mul([Expr::integer(square), ip(x, 2)]),
    ])
}

fn qt(x: &Expr, constant: i64, linear: i64, square: i64) -> Expr {
    Expr::add([
        Expr::integer(constant),
        Expr::mul([Expr::integer(linear), x.clone()]),
        Expr::mul([Expr::integer(square), ip(x, 2)]),
    ])
}

fn q4(x: &Expr, constant: i64, square: i64, quartic: i64) -> Expr {
    Expr::add([
        Expr::integer(constant),
        Expr::mul([Expr::integer(square), ip(x, 2)]),
        Expr::mul([Expr::integer(quartic), ip(x, 4)]),
    ])
}

fn polynomial_expr(x: &Expr, coefficients: &[i64]) -> Expr {
    Expr::add(
        coefficients
            .iter()
            .enumerate()
            .filter(|(_, coefficient)| **coefficient != 0)
            .map(|(degree, coefficient)| {
                Expr::mul([
                    Expr::integer(*coefficient),
                    Expr::pow(x.clone(), degree as i64).expect("valid corpus degree"),
                ])
            }),
    )
}

fn quartic_derivative(x: &Expr, square: i64, quartic: i64) -> Expr {
    Expr::add([
        Expr::mul([Expr::integer(2 * square), x.clone()]),
        Expr::mul([
            Expr::integer(4 * quartic),
            Expr::pow(x.clone(), 3).expect("cubic"),
        ]),
    ])
}
