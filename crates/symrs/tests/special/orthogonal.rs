//! Public-surface tests for exact classical orthogonal polynomials.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};

use symrs::math::{
    MAX_LEGENDRE_DEGREE, Polynomial, associated_laguerre_polynomial, chebyshev_t_polynomial,
    chebyshev_u_polynomial, differentiate, hermite_h_polynomial, hermite_he_polynomial,
    laguerre_l_polynomial,
};
use symrs::{Expr, Symbol};

// The all-pairs moment check is cubic. Keep that grid dense and exercise
// higher degrees separately through their recurrences and ODEs.
const MOMENT_GRID: usize = 32;

fn variable() -> Symbol {
    Symbol::new("x")
}

fn x() -> Expr {
    Expr::symbol("x")
}

// A symbolic parameter gives a dense bivariate polynomial. At high degree
// use a nonintegral parameter to keep the residual check univariate.
fn laguerre_parameter(degree: usize) -> Expr {
    if degree <= MOMENT_GRID {
        Expr::symbol("alpha")
    } else {
        rational_expr(3, 2)
    }
}

fn rational(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(BigInt::from(numerator), BigInt::from(denominator))
}

fn rational_expr(numerator: i64, denominator: i64) -> Expr {
    Expr::rational(numerator, denominator).expect("nonzero denominator")
}

fn assert_polynomial_zero(expression: &Expr) {
    let polynomial = Polynomial::from_expr(expression).expect("exact polynomial expression");
    assert!(polynomial.is_zero(), "nonzero residual: {expression}");
}

fn factorial(value: u32) -> BigInt {
    let mut result = BigInt::one();
    for factor in 2..=value {
        result *= factor;
    }
    result
}

fn binomial(n: u32, k: u32) -> BigInt {
    let k = k.min(n - k);
    let mut result = BigInt::one();
    for step in 0..k {
        result = result * BigInt::from(n - step) / BigInt::from(step + 1);
    }
    result
}

fn double_factorial_odd(half_power: u32) -> BigInt {
    let mut result = BigInt::one();
    let mut factor = 1;
    while factor <= 2 * half_power {
        result *= factor;
        factor += 2;
    }
    result
}

fn assert_orthogonality(
    family: &str,
    polynomial: impl Fn(usize, &Symbol) -> Expr,
    moment: impl Fn(u32) -> BigRational,
    norm: impl Fn(u32) -> BigRational,
) {
    let variable = variable();
    let coefficients: Vec<Vec<_>> = (0..=MOMENT_GRID)
        .map(|degree| {
            let expression = polynomial(degree, &variable);
            let polynomial = Polynomial::from_expr(&expression).expect("exact polynomial");
            assert!(
                polynomial
                    .variables()
                    .iter()
                    .all(|symbol| symbol == &variable),
                "unexpected variables in {family}_{degree}: {expression}"
            );
            polynomial
                .terms()
                .map(|(powers, coefficient)| {
                    (
                        powers.first().copied().unwrap_or(0) as usize,
                        coefficient.clone(),
                    )
                })
                .collect()
        })
        .collect();
    let moments: Vec<_> = (0..=2 * MOMENT_GRID as u32).map(moment).collect();

    for (left, polynomial) in coefficients.iter().enumerate() {
        // Integrate p_left(x) x^k once per k, then reuse it for every p_right.
        let weighted: Vec<BigRational> = (0..=MOMENT_GRID)
            .map(|k| {
                polynomial
                    .iter()
                    .map(|(power, coefficient)| coefficient * &moments[power + k])
                    .sum()
            })
            .collect();
        for (right, polynomial) in coefficients.iter().enumerate().skip(left) {
            let inner: BigRational = polynomial
                .iter()
                .map(|(power, coefficient)| coefficient * &weighted[*power])
                .sum();
            let expected = if left == right {
                norm(left as u32)
            } else {
                BigRational::zero()
            };
            assert_eq!(inner, expected, "{family}_{left} {family}_{right}");
        }
    }
}

#[test]
fn public_low_degree_values_match_the_classical_polynomials() {
    let variable = Symbol::new("x");
    let x = Expr::symbol("x");
    let x_squared = Expr::pow(x.clone(), 2).unwrap();
    let x_cubed = Expr::pow(x.clone(), 3).unwrap();
    let alpha = Expr::symbol("alpha");
    let alpha_squared = Expr::pow(alpha.clone(), 2).unwrap();

    assert_eq!(
        chebyshev_t_polynomial(0, &variable).unwrap(),
        Expr::integer(1)
    );
    assert_eq!(chebyshev_t_polynomial(1, &variable).unwrap(), x.clone());
    assert_eq!(
        chebyshev_t_polynomial(2, &variable).unwrap(),
        Expr::add([
            Expr::integer(-1),
            Expr::mul([Expr::integer(2), x_squared.clone()]),
        ])
    );
    assert_eq!(
        chebyshev_t_polynomial(3, &variable).unwrap(),
        Expr::add([
            Expr::mul([Expr::integer(-3), x.clone()]),
            Expr::mul([Expr::integer(4), x_cubed.clone()]),
        ])
    );

    assert_eq!(
        chebyshev_u_polynomial(0, &variable).unwrap(),
        Expr::integer(1)
    );
    assert_eq!(
        chebyshev_u_polynomial(1, &variable).unwrap(),
        Expr::mul([Expr::integer(2), x.clone()])
    );
    assert_eq!(
        chebyshev_u_polynomial(2, &variable).unwrap(),
        Expr::add([
            Expr::integer(-1),
            Expr::mul([Expr::integer(4), x_squared.clone()]),
        ])
    );
    assert_eq!(
        chebyshev_u_polynomial(3, &variable).unwrap(),
        Expr::add([
            Expr::mul([Expr::integer(-4), x.clone()]),
            Expr::mul([Expr::integer(8), x_cubed.clone()]),
        ])
    );

    assert_eq!(
        hermite_h_polynomial(0, &variable).unwrap(),
        Expr::integer(1)
    );
    assert_eq!(
        hermite_h_polynomial(1, &variable).unwrap(),
        Expr::mul([Expr::integer(2), x.clone()])
    );
    assert_eq!(
        hermite_h_polynomial(2, &variable).unwrap(),
        Expr::add([
            Expr::integer(-2),
            Expr::mul([Expr::integer(4), x_squared.clone()]),
        ])
    );
    assert_eq!(
        hermite_h_polynomial(3, &variable).unwrap(),
        Expr::add([
            Expr::mul([Expr::integer(-12), x.clone()]),
            Expr::mul([Expr::integer(8), x_cubed.clone()]),
        ])
    );

    assert_eq!(
        hermite_he_polynomial(0, &variable).unwrap(),
        Expr::integer(1)
    );
    assert_eq!(hermite_he_polynomial(1, &variable).unwrap(), x.clone());
    assert_eq!(
        hermite_he_polynomial(2, &variable).unwrap(),
        Expr::add([Expr::integer(-1), x_squared.clone()])
    );
    assert_eq!(
        hermite_he_polynomial(3, &variable).unwrap(),
        Expr::add([Expr::mul([Expr::integer(-3), x.clone()]), x_cubed.clone(),])
    );

    assert_eq!(
        laguerre_l_polynomial(0, &variable).unwrap(),
        Expr::integer(1)
    );
    assert_eq!(
        laguerre_l_polynomial(1, &variable).unwrap(),
        Expr::add([Expr::integer(1), Expr::mul([Expr::integer(-1), x.clone()])])
    );
    assert_eq!(
        laguerre_l_polynomial(2, &variable).unwrap(),
        Expr::add([
            Expr::integer(1),
            Expr::mul([Expr::integer(-2), x.clone()]),
            Expr::mul([rational_expr(1, 2), x_squared.clone()]),
        ])
    );
    assert_eq!(
        laguerre_l_polynomial(3, &variable).unwrap(),
        Expr::add([
            Expr::integer(1),
            Expr::mul([Expr::integer(-3), x.clone()]),
            Expr::mul([rational_expr(3, 2), x_squared.clone()]),
            Expr::mul([rational_expr(-1, 6), x_cubed.clone()]),
        ])
    );

    assert_eq!(
        associated_laguerre_polynomial(1, &alpha, &variable).unwrap(),
        Expr::add([
            Expr::integer(1),
            alpha.clone(),
            Expr::mul([Expr::integer(-1), x.clone()]),
        ])
    );
    assert_eq!(
        associated_laguerre_polynomial(2, &alpha, &variable).unwrap(),
        Expr::add([
            Expr::integer(1),
            Expr::mul([rational_expr(3, 2), alpha.clone()]),
            Expr::mul([rational_expr(1, 2), alpha_squared]),
            Expr::mul([Expr::integer(-2), x.clone()]),
            Expr::mul([Expr::integer(-1), alpha, x.clone()]),
            Expr::mul([rational_expr(1, 2), x_squared]),
        ])
    );
    assert_eq!(
        associated_laguerre_polynomial(2, &Expr::integer(1), &variable).unwrap(),
        Expr::add([
            Expr::integer(3),
            Expr::mul([Expr::integer(-3), x]),
            Expr::mul([
                rational_expr(1, 2),
                Expr::pow(Expr::symbol("x"), 2).unwrap()
            ]),
        ])
    );
}

#[test]
fn public_polynomials_satisfy_their_three_term_recurrences() {
    let variable = variable();
    let x = x();

    for n in (1..MOMENT_GRID).chain([63, 127, 1024]) {
        let t_previous = chebyshev_t_polynomial(n - 1, &variable).unwrap();
        let t_current = chebyshev_t_polynomial(n, &variable).unwrap();
        let t_next = chebyshev_t_polynomial(n + 1, &variable).unwrap();
        assert_polynomial_zero(&Expr::add([
            t_next,
            Expr::mul([Expr::integer(-2), x.clone(), t_current]),
            t_previous,
        ]));

        let u_previous = chebyshev_u_polynomial(n - 1, &variable).unwrap();
        let u_current = chebyshev_u_polynomial(n, &variable).unwrap();
        let u_next = chebyshev_u_polynomial(n + 1, &variable).unwrap();
        assert_polynomial_zero(&Expr::add([
            u_next,
            Expr::mul([Expr::integer(-2), x.clone(), u_current]),
            u_previous,
        ]));

        let h_previous = hermite_h_polynomial(n - 1, &variable).unwrap();
        let h_current = hermite_h_polynomial(n, &variable).unwrap();
        let h_next = hermite_h_polynomial(n + 1, &variable).unwrap();
        assert_polynomial_zero(&Expr::add([
            h_next,
            Expr::mul([Expr::integer(-2), x.clone(), h_current]),
            Expr::mul([Expr::integer(2 * n as i64), h_previous]),
        ]));

        let he_previous = hermite_he_polynomial(n - 1, &variable).unwrap();
        let he_current = hermite_he_polynomial(n, &variable).unwrap();
        let he_next = hermite_he_polynomial(n + 1, &variable).unwrap();
        assert_polynomial_zero(&Expr::add([
            he_next,
            Expr::mul([Expr::integer(-1), x.clone(), he_current]),
            Expr::mul([Expr::integer(n as i64), he_previous]),
        ]));

        let l_previous = laguerre_l_polynomial(n - 1, &variable).unwrap();
        let l_current = laguerre_l_polynomial(n, &variable).unwrap();
        let l_next = laguerre_l_polynomial(n + 1, &variable).unwrap();
        assert_polynomial_zero(&Expr::add([
            Expr::mul([Expr::integer((n + 1) as i64), l_next]),
            Expr::mul([Expr::integer(-((2 * n + 1) as i64)), l_current.clone()]),
            Expr::mul([x.clone(), l_current]),
            Expr::mul([Expr::integer(n as i64), l_previous]),
        ]));

        let alpha = laguerre_parameter(n);
        let a_previous = associated_laguerre_polynomial(n - 1, &alpha, &variable).unwrap();
        let a_current = associated_laguerre_polynomial(n, &alpha, &variable).unwrap();
        let a_next = associated_laguerre_polynomial(n + 1, &alpha, &variable).unwrap();
        assert_polynomial_zero(&Expr::add([
            Expr::mul([Expr::integer((n + 1) as i64), a_next]),
            Expr::mul([Expr::integer(-((2 * n + 1) as i64)), a_current.clone()]),
            Expr::mul([Expr::integer(-1), alpha.clone(), a_current.clone()]),
            Expr::mul([x.clone(), a_current]),
            Expr::mul([Expr::integer(n as i64), a_previous.clone()]),
            Expr::mul([alpha.clone(), a_previous]),
        ]));
    }
}

#[test]
fn public_polynomials_satisfy_their_differential_equations() {
    let variable = variable();
    let x = x();
    let x_squared = Expr::pow(x.clone(), 2).unwrap();
    let one_minus_x_squared =
        Expr::add([Expr::integer(1), Expr::mul([Expr::integer(-1), x_squared])]);

    for degree in (0..=MOMENT_GRID).chain([64, 128, 1025]) {
        let n = degree as i64;

        let t = chebyshev_t_polynomial(degree, &variable).unwrap();
        let t_first = differentiate(&t, &variable).unwrap();
        let t_second = differentiate(&t_first, &variable).unwrap();
        assert_polynomial_zero(&Expr::add([
            Expr::mul([one_minus_x_squared.clone(), t_second]),
            Expr::mul([Expr::integer(-1), x.clone(), t_first]),
            Expr::mul([Expr::integer(n * n), t]),
        ]));

        let u = chebyshev_u_polynomial(degree, &variable).unwrap();
        let u_first = differentiate(&u, &variable).unwrap();
        let u_second = differentiate(&u_first, &variable).unwrap();
        assert_polynomial_zero(&Expr::add([
            Expr::mul([one_minus_x_squared.clone(), u_second]),
            Expr::mul([Expr::integer(-3), x.clone(), u_first]),
            Expr::mul([Expr::integer(n * (n + 2)), u]),
        ]));

        let h = hermite_h_polynomial(degree, &variable).unwrap();
        let h_first = differentiate(&h, &variable).unwrap();
        let h_second = differentiate(&h_first, &variable).unwrap();
        assert_polynomial_zero(&Expr::add([
            h_second,
            Expr::mul([Expr::integer(-2), x.clone(), h_first]),
            Expr::mul([Expr::integer(2 * n), h]),
        ]));

        let he = hermite_he_polynomial(degree, &variable).unwrap();
        let he_first = differentiate(&he, &variable).unwrap();
        let he_second = differentiate(&he_first, &variable).unwrap();
        assert_polynomial_zero(&Expr::add([
            he_second,
            Expr::mul([Expr::integer(-1), x.clone(), he_first]),
            Expr::mul([Expr::integer(n), he]),
        ]));

        let l = laguerre_l_polynomial(degree, &variable).unwrap();
        let l_first = differentiate(&l, &variable).unwrap();
        let l_second = differentiate(&l_first, &variable).unwrap();
        assert_polynomial_zero(&Expr::add([
            Expr::mul([x.clone(), l_second]),
            l_first.clone(),
            Expr::mul([Expr::integer(-1), x.clone(), l_first]),
            Expr::mul([Expr::integer(n), l]),
        ]));

        let alpha = laguerre_parameter(degree);
        let alpha_plus_one = Expr::add([alpha.clone(), Expr::integer(1)]);
        let a = associated_laguerre_polynomial(degree, &alpha, &variable).unwrap();
        let a_first = differentiate(&a, &variable).unwrap();
        let a_second = differentiate(&a_first, &variable).unwrap();
        assert_polynomial_zero(&Expr::add([
            Expr::mul([x.clone(), a_second]),
            Expr::mul([alpha_plus_one.clone(), a_first.clone()]),
            Expr::mul([Expr::integer(-1), x.clone(), a_first]),
            Expr::mul([Expr::integer(n), a]),
        ]));
    }
}

#[test]
fn chebyshev_t_orthogonality_identity_holds_on_moment_grid() {
    assert_orthogonality(
        "T",
        |degree, variable| chebyshev_t_polynomial(degree, variable).unwrap(),
        |power| {
            if power % 2 == 1 {
                return BigRational::zero();
            }
            let half = power / 2;
            BigRational::new(binomial(power, half), BigInt::from(4).pow(half))
        },
        |degree| {
            if degree == 0 {
                BigRational::one()
            } else {
                rational(1, 2)
            }
        },
    );
}

#[test]
fn chebyshev_u_orthogonality_identity_holds_on_moment_grid() {
    assert_orthogonality(
        "U",
        |degree, variable| chebyshev_u_polynomial(degree, variable).unwrap(),
        |power| {
            if power % 2 == 1 {
                return BigRational::zero();
            }
            let half = power / 2;
            let denominator = BigInt::from(2) * BigInt::from(4).pow(half) * BigInt::from(half + 1);
            BigRational::new(binomial(power, half), denominator)
        },
        |_| rational(1, 2),
    );
}

#[test]
fn hermite_h_orthogonality_identity_holds_on_moment_grid() {
    assert_orthogonality(
        "H",
        |degree, variable| hermite_h_polynomial(degree, variable).unwrap(),
        |power| {
            if power % 2 == 1 {
                return BigRational::zero();
            }
            let half = power / 2;
            BigRational::new(double_factorial_odd(half), BigInt::from(2).pow(half))
        },
        |degree| BigRational::from_integer(BigInt::from(2).pow(degree) * factorial(degree)),
    );
}

#[test]
fn hermite_he_orthogonality_identity_holds_on_moment_grid() {
    assert_orthogonality(
        "He",
        |degree, variable| hermite_he_polynomial(degree, variable).unwrap(),
        |power| {
            if power % 2 == 1 {
                return BigRational::zero();
            }
            BigRational::from_integer(double_factorial_odd(power / 2))
        },
        |degree| BigRational::from_integer(factorial(degree)),
    );
}

#[test]
fn laguerre_orthogonality_identity_holds_on_moment_grid() {
    assert_orthogonality(
        "L",
        |degree, variable| laguerre_l_polynomial(degree, variable).unwrap(),
        |power| BigRational::from_integer(factorial(power)),
        |_| BigRational::one(),
    );
}

#[test]
fn associated_laguerre_orthogonality_identity_holds_for_integer_alpha() {
    for alpha in [1u32, 2] {
        let value = Expr::integer(i64::from(alpha));
        assert_orthogonality(
            &format!("L^{alpha}"),
            |degree, variable| associated_laguerre_polynomial(degree, &value, variable).unwrap(),
            |power| BigRational::from_integer(factorial(power + alpha)),
            |degree| BigRational::new(factorial(degree + alpha), factorial(degree)),
        );
    }
}

#[test]
fn every_public_family_rejects_unaddressable_degrees() {
    let requested = MAX_LEGENDRE_DEGREE + 1;
    let variable = variable();
    let alpha = Expr::symbol("alpha");
    let expected = Err(
        symrs::math::OrthogonalPolynomialError::DegreeLimitExceeded {
            requested,
            maximum: MAX_LEGENDRE_DEGREE,
        },
    );

    assert_eq!(chebyshev_t_polynomial(requested, &variable), expected);
    assert_eq!(chebyshev_u_polynomial(requested, &variable), expected);
    assert_eq!(hermite_h_polynomial(requested, &variable), expected);
    assert_eq!(hermite_he_polynomial(requested, &variable), expected);
    assert_eq!(laguerre_l_polynomial(requested, &variable), expected);
    assert_eq!(
        associated_laguerre_polynomial(requested, &alpha, &variable),
        expected
    );
}
