use num_bigint::BigInt;
use num_rational::BigRational;
use symrs_algebra::linear::normal_forms::DenseMatrix;

use crate::field::{ExactField, RationalField, Zp64};

use super::{FieldBasis, nullspace, product, rank};

#[test]
fn modular_elimination_tracks_original_basis_coordinates() {
    let field = Zp64::new(7).unwrap();
    let input = DenseMatrix::new(2, 3, vec![0, 2, 4, 3, 5, 6]).unwrap();
    assert_eq!(rank(field, &input), 2);
    let kernel = nullspace(field, &input).unwrap();
    assert_eq!(kernel.as_slice(), &[6, 5, 1]);
    assert_eq!(product(field, &input, &kernel).unwrap().as_slice(), &[0, 0]);

    let mut basis = FieldBasis::new(field, 3);
    assert!(basis.insert(vec![0, 3, 4]));
    assert!(basis.insert(vec![1, 1, 1]));
    assert!(!basis.insert(vec![3, 2, 4]));
    assert_eq!(basis.coordinates(&[3, 2, 4]), Some(vec![2, 3]));
    assert_eq!(basis.coordinates(&[0, 0, 1]), None);
    assert_eq!(basis.basis_matrix(1).unwrap().as_slice(), &[1, 1, 1]);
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
fn wide_zero_row_matrix_requires_no_elimination_and_checks_kernel_shape() {
    let field = Zp64::new(2).unwrap();
    let input = DenseMatrix::<u64>::new(0, usize::MAX, Vec::new()).unwrap();
    assert_eq!(rank(field, &input), 0);
    assert!(matches!(
        nullspace(field, &input),
        Err(crate::TopologyError::MatrixShape(_))
    ));
}
