use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};

use super::{
    AlgebraicNumberError, AlgebraicNumberField, MAX_ALGEBRAIC_ELEMENT_INPUT_DEGREE,
    MAX_ALGEBRAIC_FIELD_COEFFICIENT_BITS, MAX_ALGEBRAIC_FIELD_DEGREE,
    MAX_IRREDUCIBILITY_CERTIFICATE_PRIME,
};

fn polynomial(coefficients: &[i64]) -> Vec<BigInt> {
    coefficients.iter().copied().map(BigInt::from).collect()
}

fn rational(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(BigInt::from(numerator), BigInt::from(denominator))
}

fn square_root_two_field() -> AlgebraicNumberField {
    AlgebraicNumberField::new(polynomial(&[-2, 0, 1])).expect("x^2 - 2 is irreducible")
}

#[test]
fn construction_requires_a_monic_bounded_and_certified_polynomial() {
    let field = square_root_two_field();
    assert_eq!(field.irreducibility_certificate_prime(), 3);
    assert!(field.irreducibility_certificate_prime() <= MAX_IRREDUCIBILITY_CERTIFICATE_PRIME);
    assert!(field.verify_irreducibility_certificate().unwrap());
    assert_eq!(field.defining_polynomial(), polynomial(&[-2, 0, 1]));

    assert!(matches!(
        AlgebraicNumberField::new(Vec::new()),
        Err(AlgebraicNumberError::DegreeTooSmall { .. })
    ));
    assert_eq!(
        AlgebraicNumberField::new(polynomial(&[0, 0, 2])),
        Err(AlgebraicNumberError::DefiningPolynomialNotMonic {
            leading_coefficient: BigInt::from(2)
        })
    );
    let mut too_high_degree = vec![BigInt::zero(); MAX_ALGEBRAIC_FIELD_DEGREE + 2];
    *too_high_degree.last_mut().unwrap() = BigInt::one();
    assert!(matches!(
        AlgebraicNumberField::new(too_high_degree),
        Err(AlgebraicNumberError::DegreeLimitExceeded { .. })
    ));
    let too_large = BigInt::one() << (MAX_ALGEBRAIC_FIELD_COEFFICIENT_BITS as usize + 1);
    assert!(matches!(
        AlgebraicNumberField::new(vec![-too_large, BigInt::zero(), BigInt::one()]),
        Err(AlgebraicNumberError::DefiningCoefficientBitLimit { .. })
    ));
    assert!(matches!(
        AlgebraicNumberField::new(polynomial(&[-1, 0, 1])),
        Err(AlgebraicNumberError::IrreducibilityNotCertified { .. })
    ));
}

#[test]
fn canonical_reduction_and_exact_quadratic_arithmetic() {
    let field = square_root_two_field();
    let alpha = field.generator();
    let alpha_squared = alpha.multiply(&alpha).unwrap();
    assert_eq!(
        alpha_squared,
        field.from_rational(BigRational::from_integer(2.into()))
    );

    let reduced = field
        .from_coefficients(vec![
            BigRational::one(),
            BigRational::zero(),
            BigRational::one(),
        ])
        .unwrap();
    assert_eq!(
        reduced,
        field.from_rational(BigRational::from_integer(3.into()))
    );
    assert_eq!(
        reduced.as_rational(),
        Some(&BigRational::from_integer(3.into()))
    );
    assert_eq!(reduced.coefficients().len(), field.degree());

    let half = field.from_rational(rational(1, 2));
    let three_quarters_alpha = alpha
        .multiply(&field.from_rational(rational(3, 4)))
        .unwrap();
    let value = half.add(&three_quarters_alpha).unwrap();
    assert_eq!(value.coefficients(), &[rational(1, 2), rational(3, 4)]);

    let one_plus_alpha = field.one().add(&alpha).unwrap();
    assert_eq!(
        value.add(&one_plus_alpha).unwrap().coefficients(),
        &[rational(3, 2), rational(7, 4)]
    );
    assert_eq!(
        value.multiply(&one_plus_alpha).unwrap().coefficients(),
        &[rational(2, 1), rational(5, 4)]
    );

    let mut too_large = vec![BigRational::zero(); MAX_ALGEBRAIC_ELEMENT_INPUT_DEGREE + 2];
    *too_large.last_mut().unwrap() = BigRational::one();
    assert!(matches!(
        field.from_coefficients(too_large),
        Err(AlgebraicNumberError::ElementPolynomialDegreeLimit { .. })
    ));
}

#[test]
fn exact_field_operations_satisfy_sampled_ring_laws() {
    let field = square_root_two_field();
    let samples = (-1..=1)
        .flat_map(|constant| {
            let field = field.clone();
            (-1..=1).map(move |linear| {
                field
                    .from_coefficients(vec![
                        BigRational::from_integer(BigInt::from(constant)),
                        BigRational::from_integer(BigInt::from(linear)),
                    ])
                    .unwrap()
            })
        })
        .collect::<Vec<_>>();
    for left in &samples {
        for right in &samples {
            assert_eq!(left.add(right).unwrap(), right.add(left).unwrap());
            assert_eq!(left.multiply(right).unwrap(), right.multiply(left).unwrap());
            for third in &samples {
                assert_eq!(
                    left.add(right).unwrap().add(third).unwrap(),
                    left.add(&right.add(third).unwrap()).unwrap()
                );
                assert_eq!(
                    left.multiply(right).unwrap().multiply(third).unwrap(),
                    left.multiply(&right.multiply(third).unwrap()).unwrap()
                );
                assert_eq!(
                    left.multiply(&right.add(third).unwrap()).unwrap(),
                    left.multiply(right)
                        .unwrap()
                        .add(&left.multiply(third).unwrap())
                        .unwrap()
                );
            }
        }
    }
}

#[test]
fn inverse_returns_a_verified_bezout_certificate_and_rejects_zero() {
    let field = square_root_two_field();
    let alpha = field.generator();
    let value = field.one().add(&alpha).unwrap();
    let certificate = value.inverse_with_certificate().unwrap();
    let expected = alpha.subtract(&field.one()).unwrap();
    assert_eq!(certificate.original(), &value);
    assert_eq!(certificate.inverse(), &expected);
    assert!(certificate.verify());
    assert_eq!(value.multiply(certificate.inverse()).unwrap(), field.one());
    assert_eq!(value.inverse().unwrap(), expected);

    let mut invalid_certificate = certificate.clone();
    invalid_certificate.bezout_witness[0] += BigRational::one();
    assert!(!invalid_certificate.verify());

    for element in (-1..=1)
        .flat_map(|constant| (-1..=1).map(move |linear| (constant, linear)))
        .map(|(constant, linear)| {
            field
                .from_coefficients(vec![
                    BigRational::from_integer(BigInt::from(constant)),
                    BigRational::from_integer(BigInt::from(linear)),
                ])
                .unwrap()
        })
        .filter(|element| !element.is_zero())
    {
        let certificate = element.inverse_with_certificate().unwrap();
        assert!(certificate.verify());
    }

    assert_eq!(
        field.zero().inverse(),
        Err(AlgebraicNumberError::NonInvertibleElement { gcd_degree: 2 })
    );
}

#[test]
fn different_defining_fields_cannot_be_mixed() {
    let square_root_two = square_root_two_field();
    let square_root_three =
        AlgebraicNumberField::new(polynomial(&[-3, 0, 1])).expect("x^2 - 3 is irreducible");
    assert!(
        square_root_three
            .verify_irreducibility_certificate()
            .unwrap()
    );
    assert_eq!(
        square_root_two
            .generator()
            .add(&square_root_three.generator()),
        Err(AlgebraicNumberError::DifferentFields)
    );
}

#[test]
fn certified_cubic_field_reduces_and_inverts_exactly() {
    let field = AlgebraicNumberField::new(polynomial(&[-2, 0, 0, 1]))
        .expect("x^3 - 2 has an irreducible reduction modulo 7");
    assert_eq!(field.irreducibility_certificate_prime(), 7);
    let alpha = field.generator();
    let alpha_cubed = alpha.multiply(&alpha).unwrap().multiply(&alpha).unwrap();
    assert_eq!(
        alpha_cubed,
        field.from_rational(BigRational::from_integer(2.into()))
    );

    let inverse = alpha.inverse_with_certificate().unwrap();
    assert!(inverse.verify());
    assert_eq!(
        inverse.inverse().coefficients(),
        &[BigRational::zero(), BigRational::zero(), rational(1, 2)]
    );
}

#[test]
fn exact_trace_norm_and_minimal_polynomials() {
    let field = square_root_two_field();
    let alpha = field.generator();
    let one_plus_alpha = field.one().add(&alpha).unwrap();
    assert_eq!(alpha.trace().unwrap(), rational(0, 1));
    assert_eq!(alpha.norm().unwrap(), rational(-2, 1));
    assert_eq!(one_plus_alpha.trace().unwrap(), rational(2, 1));
    assert_eq!(one_plus_alpha.norm().unwrap(), rational(-1, 1));
    assert_eq!(
        one_plus_alpha.minimal_polynomial().unwrap(),
        vec![rational(-1, 1), rational(-2, 1), rational(1, 1)]
    );

    let rational_value = field.from_rational(rational(3, 2));
    assert_eq!(
        rational_value.minimal_polynomial().unwrap(),
        vec![rational(-3, 2), rational(1, 1)]
    );

    let cubic = AlgebraicNumberField::new(polynomial(&[-2, 0, 0, 1])).unwrap();
    let cubic_alpha = cubic.generator();
    assert_eq!(cubic_alpha.trace().unwrap(), rational(0, 1));
    assert_eq!(cubic_alpha.norm().unwrap(), rational(2, 1));
    assert_eq!(
        cubic_alpha.minimal_polynomial().unwrap(),
        vec![
            rational(-2, 1),
            rational(0, 1),
            rational(0, 1),
            rational(1, 1)
        ]
    );
}

#[test]
fn trace_and_norm_respect_addition_multiplication_and_inverse() {
    let field = square_root_two_field();
    let alpha = field.generator();
    let left = field.one().add(&alpha).unwrap();
    let right = field.one().subtract(&alpha).unwrap();
    assert_eq!(
        left.add(&right).unwrap().trace().unwrap(),
        left.trace().unwrap() + right.trace().unwrap()
    );
    assert_eq!(
        left.multiply(&right).unwrap().norm().unwrap(),
        left.norm().unwrap() * right.norm().unwrap()
    );
    let inverse = left.inverse().unwrap();
    assert_eq!(
        inverse.norm().unwrap(),
        BigRational::one() / left.norm().unwrap()
    );
}
