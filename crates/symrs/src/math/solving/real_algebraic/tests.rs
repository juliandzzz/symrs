use super::*;
use crate::Expr;
use num_bigint::BigInt;

fn polynomial(expression: Expr) -> Polynomial {
    Polynomial::from_expr(&expression).expect("test expression is a polynomial")
}

fn x() -> Expr {
    Expr::symbol("x")
}

fn pow(expression: Expr, exponent: u32) -> Expr {
    Expr::pow(expression, exponent).expect("nonnegative exponent")
}

fn rational(numerator: i64, denominator: i64) -> Expr {
    Expr::rational(numerator, denominator).expect("nonzero test denominator")
}

fn roots(expression: Expr) -> Vec<RealAlgebraic> {
    real_roots(&polynomial(expression)).expect("root isolation succeeds")
}

#[test]
fn isolates_distinct_roots_of_repeated_and_high_degree_polynomials() {
    let quadratic = Expr::add([pow(x(), 2), Expr::integer(-2)]);
    let repeated_roots = roots(pow(quadratic.clone(), 2));
    assert_eq!(repeated_roots.len(), 2);
    assert_eq!(
        repeated_roots[0].compare(&repeated_roots[1]).unwrap(),
        Ordering::Less
    );
    for root in &repeated_roots {
        root.verify_certificate().unwrap();
        assert_eq!(root.defining_polynomial().terms().count(), 2);
    }

    let cubic = roots(Expr::add([pow(x(), 3), Expr::integer(-2)]));
    assert_eq!(cubic.len(), 1);
    cubic[0].verify_certificate().unwrap();

    let quintic = roots(Expr::add([pow(x(), 5), Expr::integer(-2)]));
    assert_eq!(quintic.len(), 1);
    quintic[0].verify_certificate().unwrap();

    let no_real_roots = roots(Expr::add([pow(x(), 2), Expr::integer(1)]));
    assert!(no_real_roots.is_empty());
}

#[test]
fn handles_close_rational_roots_large_coefficients_and_degenerate_inputs() {
    let first = Expr::add([x(), Expr::mul([Expr::integer(-1), rational(1, 1000)])]);
    let second = Expr::add([x(), Expr::mul([Expr::integer(-1), rational(1001, 1000)])]);
    let close_roots = roots(Expr::mul([first, second]));
    assert_eq!(close_roots.len(), 2);
    assert_eq!(
        close_roots[0].compare(&close_roots[1]).unwrap(),
        Ordering::Less
    );

    let large_factor = BigInt::from(1_000_000u32);
    let first_irrational_factor = Expr::add([pow(x(), 2), Expr::integer(-2)]);
    let second_irrational_factor = Expr::add([
        Expr::mul([Expr::integer(large_factor.clone()), pow(x(), 2)]),
        Expr::integer(-BigInt::from(2) * &large_factor - BigInt::from(1)),
    ]);
    let nearby_irrational_roots = roots(Expr::mul([
        first_irrational_factor,
        second_irrational_factor,
    ]));
    assert_eq!(nearby_irrational_roots.len(), 4);
    for pair in nearby_irrational_roots.windows(2) {
        assert_eq!(pair[0].compare(&pair[1]).unwrap(), Ordering::Less);
    }

    let large = BigInt::from(10u8).pow(30);
    let scaled_quadratic = polynomial(Expr::add([
        Expr::mul([Expr::integer(large.clone()), pow(x(), 2)]),
        Expr::integer(-BigInt::from(2) * large),
    ]));
    assert_eq!(real_roots(&scaled_quadratic).unwrap().len(), 2);

    let constant = polynomial(Expr::integer(17));
    assert!(real_roots(&constant).unwrap().is_empty());
    assert_eq!(
        real_roots(&Polynomial::zero()).unwrap_err(),
        RealAlgebraicError::ZeroPolynomial,
    );
}

#[test]
fn reports_explicit_resource_exhaustion_without_partial_roots() {
    let polynomial = polynomial(Expr::add([pow(x(), 2), Expr::integer(-2)]));
    let limits = RealAlgebraicLimits {
        max_degree: 1,
        ..RealAlgebraicLimits::default()
    };
    assert!(matches!(
        real_roots_with_limits(&polynomial, limits),
        Err(RealAlgebraicError::ResourceLimit {
            resource: RealAlgebraicResource::Degree,
            ..
        })
    ));

    let roots = real_roots(&polynomial).unwrap();
    assert!(matches!(
        roots[1].add_with_limits(&roots[1], limits),
        Err(RealAlgebraicError::ResourceLimit {
            resource: RealAlgebraicResource::Degree,
            ..
        })
    ));
}

#[test]
fn equality_comparison_and_all_exact_arithmetic_operations() {
    let sqrt_two_roots = roots(Expr::add([pow(x(), 2), Expr::integer(-2)]));
    let sqrt_two = sqrt_two_roots[1].clone();
    let alternate = roots(Expr::add([
        Expr::mul([Expr::integer(3), pow(x(), 2)]),
        Expr::integer(-6),
    ]))[1]
        .clone();
    assert!(sqrt_two.equals(&alternate).unwrap());
    assert_eq!(sqrt_two.compare(&alternate).unwrap(), Ordering::Equal);

    let two = RealAlgebraic::from_rational(BigRational::from_integer(BigInt::from(2))).unwrap();
    let one = RealAlgebraic::from_rational(BigRational::one()).unwrap();
    let zero = RealAlgebraic::from_rational(BigRational::zero()).unwrap();
    assert!(sqrt_two.multiply(&sqrt_two).unwrap().equals(&two).unwrap());
    assert!(
        sqrt_two
            .add(&sqrt_two)
            .unwrap()
            .equals(&roots(Expr::add([pow(x(), 2), Expr::integer(-8),]))[1])
            .unwrap()
    );
    assert!(sqrt_two.subtract(&sqrt_two).unwrap().equals(&zero).unwrap());
    assert!(sqrt_two.divide(&sqrt_two).unwrap().equals(&one).unwrap());
    assert!(
        sqrt_two
            .negate()
            .unwrap()
            .equals(&sqrt_two_roots[0])
            .unwrap()
    );

    let rational_scale = sqrt_two
        .scale_rational(&BigRational::new(BigInt::from(3), BigInt::from(2)))
        .unwrap();
    let expected = roots(Expr::add([
        Expr::mul([Expr::integer(4), pow(x(), 2)]),
        Expr::integer(-18),
    ]))[1]
        .clone();
    assert!(rational_scale.equals(&expected).unwrap());

    assert_eq!(
        sqrt_two.divide(&zero).unwrap_err(),
        RealAlgebraicError::DivisionByZero,
    );
}

#[test]
fn division_saturates_zero_roots_from_reducible_defining_polynomials() {
    let reducible = roots(Expr::mul([x(), Expr::add([x(), Expr::integer(-1)])]));
    let one_root = reducible[1].clone();
    let quotient = one_root.divide(&one_root).unwrap();
    let one = RealAlgebraic::from_rational(BigRational::one()).unwrap();
    assert!(quotient.equals(&one).unwrap());
}

#[test]
fn combines_roots_from_different_defining_polynomials_exactly() {
    let sqrt_two = roots(Expr::add([pow(x(), 2), Expr::integer(-2)]))[1].clone();
    let sqrt_three = roots(Expr::add([pow(x(), 2), Expr::integer(-3)]))[1].clone();
    let sum = sqrt_two.add(&sqrt_three).unwrap();
    let sum_roots = roots(Expr::add([
        pow(x(), 4),
        Expr::mul([Expr::integer(-10), pow(x(), 2)]),
        Expr::integer(1),
    ]));
    assert!(sum.equals(&sum_roots[3]).unwrap());

    let difference = sqrt_three.subtract(&sqrt_two).unwrap();
    assert!(difference.equals(&sum_roots[2]).unwrap());

    let product = sqrt_two.multiply(&sqrt_three).unwrap();
    let sqrt_six = roots(Expr::add([pow(x(), 2), Expr::integer(-6)]))[1].clone();
    assert!(product.equals(&sqrt_six).unwrap());

    let quotient = sqrt_two.divide(&sqrt_three).unwrap();
    let sqrt_two_thirds = roots(Expr::add([
        Expr::mul([Expr::integer(3), pow(x(), 2)]),
        Expr::integer(-2),
    ]))[1]
        .clone();
    assert!(quotient.equals(&sqrt_two_thirds).unwrap());
}
