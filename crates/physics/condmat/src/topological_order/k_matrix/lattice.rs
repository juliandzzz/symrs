use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::Zero;
use symrs_algebra::linear::{
    CanonicalField, dense_modular, exact_ldl::sylvester_inertia, normal_forms::DenseMatrix,
};

use crate::topological_order::error::Result;

use super::algebra_failure;

pub(super) fn determinant(matrix: &DenseMatrix<BigInt>) -> Result<BigInt> {
    dense_modular::determinant(matrix)?
        .ok_or_else(|| algebra_failure("could not certify K-matrix determinant"))
}

pub(super) fn inverse(matrix: &DenseMatrix<BigInt>) -> Result<DenseMatrix<BigRational>> {
    dense_modular::inverse_integer(matrix)?
        .ok_or_else(|| algebra_failure("could not certify lattice inverse"))
}

pub(super) fn inertia(matrix: &DenseMatrix<BigInt>) -> Result<(usize, usize)> {
    let rational = DenseMatrix::from_fn(matrix.rows(), matrix.cols(), |i, j| {
        BigRational::from_integer(matrix[(i, j)].clone())
    })?;
    let inertia = sylvester_inertia(&CanonicalField::new(), &rational)?
        .ok_or_else(|| algebra_failure("could not certify symmetric K-matrix inertia"))?;
    Ok((inertia.positive, inertia.negative))
}

pub(super) fn direct_sum<T: Clone + Zero>(left: &[Vec<T>], right: &[Vec<T>]) -> Vec<Vec<T>> {
    let n = left.len();
    let m = right.len();
    let mut entries = vec![vec![T::zero(); n + m]; n + m];
    let (top, bottom) = entries.split_at_mut(n);
    for (row, block) in top.iter_mut().zip(left) {
        row[..n].clone_from_slice(block);
    }
    for (row, block) in bottom.iter_mut().zip(right) {
        row[n..].clone_from_slice(block);
    }
    entries
}

pub(super) fn transpose_action(matrix: &[Vec<BigInt>], vector: &[BigInt]) -> Vec<BigInt> {
    let mut result = vec![BigInt::zero(); matrix.len()];
    for (row, coefficient) in matrix.iter().zip(vector) {
        for (total, entry) in result.iter_mut().zip(row) {
            *total += entry * coefficient;
        }
    }
    result
}

pub(super) fn congruence(entries: &[Vec<BigInt>], w: &[Vec<BigInt>]) -> Result<Vec<Vec<BigInt>>> {
    let entries = dense(entries)?;
    let w = dense(w)?;
    let right = entries.multiply(&w)?;
    let result = w.transpose().multiply(&right)?;
    Ok(dense_rows(&result))
}

pub(super) fn dense(entries: &[Vec<BigInt>]) -> Result<DenseMatrix<BigInt>> {
    let n = entries.len();
    DenseMatrix::from_fn(n, n, |i, j| entries[i][j].clone()).map_err(Into::into)
}

pub(super) fn dense_rows<T: Clone>(matrix: &DenseMatrix<T>) -> Vec<Vec<T>> {
    matrix
        .as_slice()
        .chunks_exact(matrix.cols())
        .map(<[T]>::to_vec)
        .collect()
}

pub(super) fn apply_dense(matrix: &DenseMatrix<BigInt>, vector: &[BigInt]) -> Vec<BigInt> {
    matrix
        .as_slice()
        .chunks_exact(matrix.cols())
        .map(|row| {
            row.iter()
                .zip(vector)
                .map(|(entry, coordinate)| entry * coordinate)
                .sum()
        })
        .collect()
}
