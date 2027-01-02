use num_bigint::BigInt;
use num_rational::BigRational;
use symrs_algebra::linear::normal_forms::DenseMatrix;

use crate::field::{ExactField, RationalField, Zp64};

use super::{QuotientBasis, nullspace, product, rank, rref};

#[test]
fn modular_elimination_tracks_original_basis_coordinates() {
    let field = Zp64::new(7).unwrap();
    let input = DenseMatrix::new(2, 3, vec![0, 2, 4, 3, 5, 6]).unwrap();
    assert_eq!(rank(field, &input).unwrap(), 2);
    let (reduced, pivots) = rref(field, input.clone()).unwrap();
    assert_eq!(pivots, [0, 1]);
    assert_eq!(reduced.as_slice(), &[1, 0, 1, 0, 1, 2]);
    let kernel = nullspace(field, &input).unwrap();
    assert_eq!(kernel.as_slice(), &[6, 5, 1]);
    assert_eq!(product(field, &input, &kernel).unwrap().as_slice(), &[0, 0]);

    let cycles = DenseMatrix::new(3, 3, vec![0, 1, 3, 3, 1, 2, 4, 1, 4]).unwrap();
    let basis = QuotientBasis::new(field, [], &cycles).unwrap();
    assert_eq!(basis.representatives.as_slice(), &[0, 1, 3, 1, 4, 1]);
    assert_eq!(basis.project([3, 2, 4].iter()).unwrap(), Some(vec![2, 3]));
    assert_eq!(basis.project([0, 0, 1].iter()).unwrap(), None);

    let boundary = DenseMatrix::new(3, 1, vec![0, 3, 4]).unwrap();
    let quotient = QuotientBasis::new(field, [boundary], &cycles).unwrap();
    assert_eq!(quotient.representatives.as_slice(), &[1, 1, 1]);
    assert_eq!(quotient.project([3, 2, 4].iter()).unwrap(), Some(vec![3]));
    assert_eq!(quotient.project([0, 3, 4].iter()).unwrap(), Some(vec![0]));
}

#[test]
fn scalar_normalization_preserves_large_signed_residues_and_exact_rationals() {
    let characteristic = 18_446_744_073_709_551_557;
    let field = Zp64::new(characteristic).unwrap();
    let prime = BigInt::from(characteristic);
    let integer = -(&prime * &prime + BigInt::from(42));
    assert_eq!(field.reduce_integer(&integer), characteristic - 42);
    let raw = BigRational::new_raw(BigInt::from(2), BigInt::from(-4));
    assert!(RationalField.is_valid(&raw));
    assert_eq!(
        RationalField.normalize(&raw),
        BigRational::new(BigInt::from(-1), BigInt::from(2))
    );
    let invalid = BigRational::new_raw(BigInt::from(0), BigInt::from(0));
    assert!(!RationalField.is_valid(&invalid));
}

#[test]
fn cancelled_modular_operations_do_not_return_partial_matrices() {
    let input = DenseMatrix::new(1, 1, vec![1]).unwrap();
    let token = symrs_core::CancellationToken::new();
    token.cancel();
    symrs_core::with_cancellation(&token, || {
        let field = Zp64::new(7).unwrap();
        let cancelled = crate::TopologyError::Cancelled(symrs_core::Cancelled::requested());
        assert_eq!(rank(field, &input).unwrap_err(), cancelled);
        assert_eq!(nullspace(field, &input).unwrap_err(), cancelled);
        assert_eq!(product(field, &input, &input).unwrap_err(), cancelled);
        assert_eq!(rref(field, input).unwrap_err(), cancelled);
    });
}

#[test]
fn wide_zero_row_matrix_requires_no_elimination_and_checks_kernel_shape() {
    let field = Zp64::new(2).unwrap();
    let input = DenseMatrix::<u64>::new(0, usize::MAX, Vec::new()).unwrap();
    assert_eq!(rank(field, &input).unwrap(), 0);
    assert!(matches!(
        nullspace(field, &input),
        Err(crate::TopologyError::MatrixShape(_))
    ));
}
