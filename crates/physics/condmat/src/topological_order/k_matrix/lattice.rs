use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs_algebra::linear::normal_forms::DenseMatrix;

use crate::topological_order::error::Result;

use super::algebra_failure;

/// Fraction-free elimination with row pivoting.
pub(super) fn determinant(entries: &[Vec<BigInt>]) -> BigInt {
    let mut matrix = entries.to_vec();
    let n = matrix.len();
    let mut previous = BigInt::one();
    let mut swapped = false;
    for i in 0..n - 1 {
        let Some(pivot_row) = (i..n).find(|&r| !matrix[r][i].is_zero()) else {
            return BigInt::zero();
        };
        if pivot_row != i {
            matrix.swap(i, pivot_row);
            swapped = !swapped;
        }
        let (above, below) = matrix.split_at_mut(i + 1);
        let pivot_row = &above[i];
        let pivot = &pivot_row[i];
        for row in below {
            let (left, tail) = row.split_at_mut(i + 1);
            for (entry, top) in tail.iter_mut().zip(&pivot_row[i + 1..]) {
                *entry = (&*entry * pivot - &left[i] * top) / &previous;
            }
        }
        previous = pivot.clone();
    }
    let last = matrix
        .pop()
        .and_then(|mut row| row.pop())
        .expect("positive dimension");
    if swapped { -last } else { last }
}

/// Gauss–Jordan elimination for an already nonsingular matrix.
pub(super) fn inverse(entries: &[Vec<BigInt>]) -> Vec<Vec<BigRational>> {
    let n = entries.len();
    let mut augmented: Vec<Vec<_>> = entries
        .iter()
        .enumerate()
        .map(|(i, row)| {
            row.iter()
                .cloned()
                .map(BigRational::from_integer)
                .chain((0..n).map(|j| {
                    if i == j {
                        BigRational::one()
                    } else {
                        BigRational::zero()
                    }
                }))
                .collect()
        })
        .collect();
    for i in 0..n {
        let pivot_row = (i..n)
            .find(|&r| !augmented[r][i].is_zero())
            .expect("nonsingular matrix");
        augmented.swap(i, pivot_row);
        let (above, rest) = augmented.split_at_mut(i);
        let (pivot_row, below) = rest.split_first_mut().expect("pivot row in range");
        let pivot = pivot_row[i].clone();
        for entry in &mut pivot_row[i..] {
            *entry /= &pivot;
        }
        for row in above.iter_mut().chain(below) {
            let scale = row[i].clone();
            if !scale.is_zero() {
                for (entry, pivot_entry) in row[i..].iter_mut().zip(&pivot_row[i..]) {
                    *entry -= &scale * pivot_entry;
                }
            }
        }
    }
    augmented
        .into_iter()
        .map(|mut row| row.split_off(n))
        .collect()
}

/// Congruence elimination via Schur complements of nonsingular symmetric pivots.
pub(super) fn inertia(entries: &[Vec<BigInt>]) -> (usize, usize) {
    let mut work: Vec<Vec<_>> = entries
        .iter()
        .map(|row| row.iter().cloned().map(BigRational::from_integer).collect())
        .collect();
    let mut n = work.len();
    let mut positive = 0;
    let mut negative = 0;
    while n > 0 {
        if let Some(i) = (0..n).find(|&i| !work[i][i].is_zero()) {
            swap_basis(&mut work[..n], i, n - 1);
            n -= 1;
            let (active, pivots) = work.split_at_mut(n);
            let pivot = &pivots[0][n];
            if pivot.is_positive() {
                positive += 1;
            } else {
                negative += 1;
            }
            schur_update(active, |i, j| &pivots[0][i] * &pivots[0][j] / pivot);
        } else {
            let (i, j) = (0..n)
                .find_map(|i| (i + 1..n).find(|&j| !work[i][j].is_zero()).map(|j| (i, j)))
                .expect("nondegenerate residual block");
            swap_basis(&mut work[..n], j, n - 1);
            swap_basis(&mut work[..n], i, n - 2);
            n -= 2;
            let (active, pivots) = work.split_at_mut(n);
            let (u, v) = (&pivots[0], &pivots[1]);
            let coupling = &u[n + 1];
            // The block diagonalizes on e_i + e_j and e_i - e_j, with opposite signs.
            positive += 1;
            negative += 1;
            schur_update(active, |i, j| (&u[i] * &v[j] + &v[i] * &u[j]) / coupling);
        }
    }
    (positive, negative)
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
    let right = entries.multiply(&w).map_err(algebra_failure)?;
    let result = w.transpose().multiply(&right).map_err(algebra_failure)?;
    Ok(dense_rows(&result))
}

pub(super) fn dense(entries: &[Vec<BigInt>]) -> Result<DenseMatrix<BigInt>> {
    let n = entries.len();
    DenseMatrix::from_fn(n, n, |i, j| entries[i][j].clone()).map_err(algebra_failure)
}

pub(super) fn dense_rows(matrix: &DenseMatrix<BigInt>) -> Vec<Vec<BigInt>> {
    matrix
        .as_slice()
        .chunks_exact(matrix.cols())
        .map(<[BigInt]>::to_vec)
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

fn swap_basis(matrix: &mut [Vec<BigRational>], a: usize, b: usize) {
    matrix.swap(a, b);
    for row in matrix {
        row.swap(a, b);
    }
}

fn schur_update(matrix: &mut [Vec<BigRational>], correction: impl Fn(usize, usize) -> BigRational) {
    for i in 0..matrix.len() {
        let (rows, rest) = matrix.split_at_mut(i);
        let row = &mut rest[0];
        for (j, upper) in rows.iter_mut().enumerate() {
            row[j] -= correction(i, j);
            upper[i] = row[j].clone();
        }
        row[i] -= correction(i, i);
    }
}
