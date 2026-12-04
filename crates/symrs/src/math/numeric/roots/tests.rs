use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};

use crate::math::{BinaryPrecision, HighPrecisionComplex, HighPrecisionReal};
use crate::{Expr, Symbol};

use super::{
    NumericalRootError, NumericalRootFailure, NumericalRootResult, RootPrecisionEvidence, nsolve,
};

fn x() -> Expr {
    Expr::symbol("x")
}

fn q(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(BigInt::from(numerator), BigInt::from(denominator))
}

fn rational_expr(numerator: i64, denominator: i64) -> Expr {
    Expr::rational(numerator, denominator).expect("nonzero denominator")
}

fn precision(bits: u32) -> BinaryPrecision {
    BinaryPrecision::new(bits).expect("supported test precision")
}

fn complex(real: BigRational, imaginary: BigRational, bits: u32) -> HighPrecisionComplex {
    let p = precision(bits);
    HighPrecisionComplex::new(
        HighPrecisionReal::from_rational(&real, p).expect("real start"),
        HighPrecisionReal::from_rational(&imaginary, p).expect("imaginary start"),
    )
    .expect("equal component precision")
}

fn square(expression: Expr) -> Expr {
    Expr::pow(expression, 2).expect("nonnegative power")
}

#[test]
fn irrational_real_root_returns_sturm_proof_instead_of_approximation() {
    let polynomial = Expr::add([square(x()), Expr::integer(-2)]);
    let start = complex(q(3, 2), BigRational::zero(), 128);
    let result = nsolve(&polynomial, &Symbol::new("x"), &start, precision(128)).unwrap();
    let NumericalRootResult::ProvedReal(root) = result else {
        panic!("an isolatable real root should be reported as proved");
    };
    root.verify_certificate().expect("Sturm certificate");
    let lower = root.isolating_interval().lower();
    let upper = root.isolating_interval().upper();
    assert!(lower > &BigRational::one());
    assert!(upper < &BigRational::from_integer(BigInt::from(2)));
    assert!(lower * lower < BigRational::from_integer(BigInt::from(2)));
    assert!(upper * upper > BigRational::from_integer(BigInt::from(2)));
}

#[test]
fn rational_real_root_is_proved_after_newton_reaches_it_exactly() {
    let polynomial = Expr::add([x(), rational_expr(-3, 2)]);
    let start = complex(BigRational::one(), BigRational::zero(), 96);
    let result = nsolve(&polynomial, &Symbol::new("x"), &start, precision(96)).unwrap();
    let NumericalRootResult::ProvedReal(root) = result else {
        panic!("exact rational root should not be returned as approximate");
    };
    root.verify_certificate().expect("linear root certificate");
    assert!(root.isolating_interval().contains(&q(3, 2)));
}

#[test]
fn exact_real_root_is_returned_when_newton_stagnates_below_output_resolution() {
    let leading = BigInt::one() << 100_usize;
    let polynomial = Expr::add([Expr::mul([Expr::integer(leading), x()]), Expr::integer(-1)]);
    let start = complex(BigRational::zero(), BigRational::zero(), 8);
    let result = nsolve(&polynomial, &Symbol::new("x"), &start, precision(8)).unwrap();
    let NumericalRootResult::ProvedReal(root) = result else {
        panic!("exact fallback should prove the nearby real root");
    };
    root.verify_certificate().expect("Sturm certificate");
    let exact_root = BigRational::new(BigInt::one(), BigInt::one() << 100_usize);
    assert!(root.isolating_interval().contains(&exact_root));
}

#[test]
fn irrational_complex_root_returns_exact_point_residual_without_isolator() {
    let polynomial = Expr::add([square(x()), x(), Expr::integer(1)]);
    let start = complex(q(1, 5), q(4, 5), 128);
    let result = nsolve(&polynomial, &Symbol::new("x"), &start, precision(128)).unwrap();
    let NumericalRootResult::Approximate(root) = result else {
        panic!("non-rational complex roots have no certificate in this slice");
    };
    assert!(root.value().imaginary().is_positive());
    assert!(!root.residual().squared_magnitude().is_zero());
    let threshold = BigRational::new(BigInt::one(), BigInt::one() << 240_usize);
    assert!(root.residual().squared_magnitude() < threshold);
    assert_eq!(root.precision().bits(), 128);
    assert!(root.iterations() > 0);
}

#[test]
fn exact_gaussian_rational_root_is_verified_by_substitution() {
    let polynomial = Expr::add([square(x()), Expr::integer(1)]);
    let start = complex(BigRational::zero(), BigRational::one(), 96);
    let result = nsolve(&polynomial, &Symbol::new("x"), &start, precision(96)).unwrap();
    let NumericalRootResult::ProvedGaussianRational(root) = result else {
        panic!("exact Gaussian-rational root should be proved");
    };
    assert!(root.verify());
    assert_eq!(root.real(), &BigRational::zero());
    assert_eq!(root.imaginary(), &BigRational::one());
}

#[test]
fn zero_derivative_without_root_is_a_typed_nonconvergence() {
    let polynomial = Expr::add([square(x()), Expr::integer(1)]);
    let start = complex(BigRational::zero(), BigRational::zero(), 80);
    assert!(matches!(
        nsolve(&polynomial, &Symbol::new("x"), &start, precision(80)),
        Err(NumericalRootError::NonConvergent {
            failure: NumericalRootFailure::ZeroDerivative,
            ..
        })
    ));
}

#[test]
fn close_distinct_roots_are_refused_at_insufficient_output_precision() {
    let close = Expr::add([x(), rational_expr(-1, 16)]);
    let nearby = Expr::add([x(), rational_expr(-65, 1024)]);
    let polynomial = Expr::mul([close, nearby]);
    let start = complex(q(1, 16), BigRational::zero(), 8);
    assert!(matches!(
        nsolve(&polynomial, &Symbol::new("x"), &start, precision(8)),
        Err(
            NumericalRootError::InsufficientPrecisionToDistinguishRoots {
                requested_bits: 8,
                evidence: RootPrecisionEvidence::GlobalSeparationLowerBound { .. },
            }
        )
    ));
}

#[test]
fn repeated_root_is_reported_before_newton_can_split_it() {
    let factor = Expr::add([x(), Expr::integer(-1)]);
    let polynomial = square(factor);
    let start = complex(BigRational::one(), BigRational::zero(), 80);
    assert!(matches!(
        nsolve(&polynomial, &Symbol::new("x"), &start, precision(80)),
        Err(NumericalRootError::MultipleRootDetected { multiplicity: 2 })
    ));
}

#[test]
fn a_start_at_a_rational_pole_is_a_typed_undefined_start() {
    let reciprocal = Expr::pow(x(), -1).expect("symbol reciprocal carries a nonzero guard");
    let start = complex(BigRational::zero(), BigRational::zero(), 80);
    assert!(matches!(
        nsolve(&reciprocal, &Symbol::new("x"), &start, precision(80)),
        Err(NumericalRootError::UndefinedStart { .. })
    ));
}
