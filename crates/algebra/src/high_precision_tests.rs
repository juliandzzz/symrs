use super::{
    BinaryPrecision, HighPrecisionComplex, HighPrecisionError, HighPrecisionReal,
    MAX_BINARY_PRECISION_BITS, MAX_NUMERIC_MAGNITUDE_BITS,
};
use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed};

fn precision(bits: u32) -> BinaryPrecision {
    BinaryPrecision::new(bits).unwrap()
}

fn rational(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(BigInt::from(numerator), BigInt::from(denominator))
}

fn decimal_rational(decimal: &str) -> BigRational {
    let (whole, fraction) = decimal.split_once('.').unwrap();
    let denominator = BigInt::from(10).pow(fraction.len() as u32);
    let numerator = BigInt::parse_bytes(format!("{whole}{fraction}").as_bytes(), 10).unwrap();
    BigRational::new(numerator, denominator)
}

#[test]
fn rational_conversion_and_arithmetic_preserve_binary_scale() {
    let p = precision(128);
    let third = HighPrecisionReal::from_rational(&rational(1, 3), p).unwrap();
    let half_ulp = BigRational::new(BigInt::one(), BigInt::one() << 129);
    assert!((third.to_rational() - rational(1, 3)).abs() <= half_ulp);
    assert_eq!(third.precision().bits(), 128);
    let sum = third.checked_add(&third).unwrap();
    assert_eq!(sum.to_rational(), third.to_rational() * BigInt::from(2));
    let three = HighPrecisionReal::from_integer(&BigInt::from(3), p).unwrap();
    let product_error =
        (third.checked_mul(&three).unwrap().to_rational() - BigRational::one()).abs();
    assert!(product_error < BigRational::new(BigInt::from(2), BigInt::one() << 128));
}

#[test]
fn rational_conversion_uses_nearest_ties_even_and_underflows_to_zero() {
    let p = precision(2);
    let denominator = BigInt::from(8);
    for (numerator, expected) in [(1, 0), (3, 2), (5, 2), (7, 4)] {
        let value = HighPrecisionReal::from_rational(
            &BigRational::new(BigInt::from(numerator), denominator.clone()),
            p,
        )
        .unwrap();
        assert_eq!(value.significand, BigInt::from(expected));
    }
    let tiny = BigRational::new(BigInt::one(), BigInt::one() << 100);
    assert!(
        HighPrecisionReal::from_rational(&tiny, precision(32))
            .unwrap()
            .is_zero()
    );
}

#[test]
fn rejects_nonfinite_inputs_precision_mismatch_and_magnitude_overflow() {
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(
            HighPrecisionReal::from_f64(value, precision(64)),
            Err(HighPrecisionError::NonFiniteInput)
        );
    }
    assert_eq!(
        HighPrecisionReal::one(precision(32)).checked_add(&HighPrecisionReal::one(precision(64))),
        Err(HighPrecisionError::PrecisionMismatch {
            left: 32,
            right: 64
        })
    );
    let too_large = BigInt::one() << MAX_NUMERIC_MAGNITUDE_BITS as usize;
    assert_eq!(
        HighPrecisionReal::from_integer(&too_large, precision(32)),
        Err(HighPrecisionError::MagnitudeOverflow)
    );
    assert!(BinaryPrecision::new(MAX_BINARY_PRECISION_BITS + 1).is_err());
}

#[test]
fn square_root_is_nonnegative_and_matches_exact_squares() {
    let p = precision(128);
    let four = HighPrecisionReal::from_integer(&BigInt::from(4), p).unwrap();
    assert_eq!(
        four.sqrt().unwrap(),
        HighPrecisionReal::from_integer(&BigInt::from(2), p).unwrap()
    );
    let minus_one = HighPrecisionReal::from_integer(&BigInt::from(-1), p).unwrap();
    assert_eq!(
        minus_one.sqrt(),
        Err(HighPrecisionError::NegativeSquareRoot)
    );
    assert_eq!(
        HighPrecisionReal::zero(p).ln(),
        Err(HighPrecisionError::NonPositiveLogarithm)
    );
}

#[test]
fn exp_reports_overflow_and_finite_underflow() {
    let p = precision(64);
    let positive = HighPrecisionReal::from_integer(&BigInt::from(20_000), p).unwrap();
    assert_eq!(positive.exp(), Err(HighPrecisionError::MagnitudeOverflow));
    let negative = positive.negated();
    assert!(negative.exp().unwrap().is_zero());
}

#[test]
fn elementary_functions_match_high_precision_reference_values() {
    let p = precision(192);
    let one = HighPrecisionReal::one(p);
    let sqrt_two = HighPrecisionReal::from_integer(&BigInt::from(2), p)
        .unwrap()
        .sqrt()
        .unwrap();
    let exp_one = one.exp().unwrap();
    let ln_two = HighPrecisionReal::from_integer(&BigInt::from(2), p)
        .unwrap()
        .ln()
        .unwrap();
    let sin_one = one.sin().unwrap();
    let references = [
        (
            &sqrt_two,
            "1.41421356237309504880168872420969807856967187537694",
        ),
        (
            &exp_one,
            "2.71828182845904523536028747135266249775724709369995",
        ),
        (
            &ln_two,
            "0.69314718055994530941723212145817656807550013436026",
        ),
        (
            &sin_one,
            "0.84147098480789650665250232163029899962256306079837",
        ),
    ];
    for (value, decimal) in references {
        let error = (value.to_rational() - decimal_rational(decimal)).abs();
        assert!(
            error < BigRational::new(BigInt::one(), BigInt::from(10).pow(45)),
            "{value} differs from {decimal} by {error}"
        );
    }
    let sin_squared = one.sin().unwrap().checked_mul(&one.sin().unwrap()).unwrap();
    let cos_squared = one.cos().unwrap().checked_mul(&one.cos().unwrap()).unwrap();
    let identity_error =
        (sin_squared.checked_add(&cos_squared).unwrap().to_rational() - BigRational::one()).abs();
    assert!(identity_error < BigRational::new(BigInt::one(), BigInt::one() << 180));
}

#[test]
fn increasing_precision_improves_sqrt_two_error() {
    let reference = decimal_rational("1.41421356237309504880168872420969807856967187537694");
    let errors = [32, 64, 128].map(|bits| {
        let value = HighPrecisionReal::from_integer(&BigInt::from(2), precision(bits))
            .unwrap()
            .sqrt()
            .unwrap()
            .to_rational();
        (value - &reference).abs()
    });
    assert!(errors[1] < errors[0]);
    assert!(errors[2] < errors[1]);
}

#[test]
fn complex_arithmetic_has_exact_integer_cases_and_rounded_rationals() {
    let p = precision(128);
    let integer = |value| HighPrecisionReal::from_integer(&BigInt::from(value), p).unwrap();
    let left = HighPrecisionComplex::new(integer(1), integer(2)).unwrap();
    let right = HighPrecisionComplex::new(integer(3), integer(-1)).unwrap();
    let product = left.checked_mul(&right).unwrap();
    assert_eq!(product.real(), &integer(5));
    assert_eq!(product.imaginary(), &integer(5));
    let quotient = left.checked_div(&right).unwrap();
    let half_ulp = BigRational::new(BigInt::one(), BigInt::one() << 129);
    assert!((quotient.real().to_rational() - rational(1, 10)).abs() <= half_ulp);
    let imaginary_error = (quotient.imaginary().to_rational() - rational(7, 10)).abs();
    assert!(imaginary_error <= half_ulp);
    assert_eq!(
        left.checked_div(&HighPrecisionComplex::zero(p)),
        Err(HighPrecisionError::DivisionByZero)
    );
}
