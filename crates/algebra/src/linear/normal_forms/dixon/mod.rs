//! Sparse p-adic solves over the rationals. A modular image is a proposal,
//! never an inconsistency or rank certificate by itself.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_core::{Cancelled, check_cancelled};
use thiserror::Error;

use super::{NormalFormError, SparseIntegerMatrix};
use crate::linear::dense_entry_count;
use crate::modular::{large_prime_fields, number_theory::integer_lcm};
use lift::Dixon;

mod lift;

/// Invalid input or an interrupted computation, distinct from inconsistency.
#[derive(Clone, Copy, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum DixonError {
    #[error(transparent)]
    Matrix(#[from] NormalFormError),
    #[error("expected {rows} right-hand side entries, got {entries}")]
    RightHandSide { rows: usize, entries: usize },
    #[error("a rational coefficient has a zero denominator")]
    ZeroDenominator,
    #[error("Dixon workspace or output does not fit in memory")]
    Storage,
    #[error("no available prime yielded a certified lift")]
    ExhaustedPrimes,
}

impl From<Cancelled> for DixonError {
    fn from(error: Cancelled) -> Self {
        Self::Matrix(error.into())
    }
}

/// Solve `A x = b` over ℚ, including rectangular and singular systems.
/// Returns one exactly verified solution, or `None` only after verifying
/// a contradiction `Aᵀ y = 0`, `bᵀ y = 1` over ℚ.
///
/// # Errors
/// Returns an error for a length mismatch, cancellation, insufficient storage
/// or exhaustion of the image primes without a certificate.
pub fn solve_integer(
    matrix: &SparseIntegerMatrix,
    rhs: &[BigInt],
) -> Result<Option<Vec<BigRational>>, DixonError> {
    let (rows, columns) = matrix.shape();
    check_rhs(rows, rhs.len())?;
    dense_entry_count::<BigRational>(1, columns).ok_or(DixonError::Storage)?;
    let mut dual = None;
    for field in large_prime_fields(usize::MAX) {
        let system = Dixon::new(matrix, field)?;
        if let Some(solution) = system.solve(rhs)? {
            return Ok(Some(solution));
        }
        // A bad prime can lose rank, even making a consistent system look
        // inconsistent. Retry unless the transposed system gives a witness.
        let (transpose, unit) = match &dual {
            Some(problem) => problem,
            None => dual.insert(contradiction_system(matrix, rhs)?),
        };
        if Dixon::new(transpose, field)?.solve(unit)?.is_some() {
            return Ok(None);
        }
    }
    Err(DixonError::ExhaustedPrimes)
}

/// Return the canonical right kernel over ℚ, one vector per free column
/// in increasing order, with the identity on the free coordinates.
///
/// # Errors
/// Returns an error on cancellation, insufficient storage or exhausted primes.
pub fn nullspace_integer(
    matrix: &SparseIntegerMatrix,
) -> Result<Vec<Vec<BigRational>>, DixonError> {
    check_cancelled()?;
    let (_, columns) = matrix.shape();
    dense_entry_count::<BigRational>(1, columns).ok_or(DixonError::Storage)?;
    for field in large_prime_fields(usize::MAX) {
        if let Some(basis) = Dixon::new(matrix, field)?.nullspace()? {
            return Ok(basis);
        }
    }
    Err(DixonError::ExhaustedPrimes)
}

/// Like [`solve_integer`], with rational triplets and right-hand side.
/// Indices are zero-based. Repeated entries are summed; denominators are
/// cleared independently in each augmented row before choosing a prime.
///
/// # Errors
/// Also rejects out-of-range indices and zero denominators.
pub fn solve_rational(
    rows: usize,
    columns: usize,
    entries: impl IntoIterator<Item = (usize, usize, BigRational)>,
    rhs: &[BigRational],
) -> Result<Option<Vec<BigRational>>, DixonError> {
    check_rhs(rows, rhs.len())?;
    let (matrix, right) = clear_rows(rows, columns, entries, rhs)?;
    solve_integer(&matrix, &right)
}

/// Like [`nullspace_integer`], with zero-based rational triplets. Duplicate
/// entries are summed. Row scaling preserves the kernel and its free columns.
///
/// # Errors
/// Also rejects out-of-range indices and zero denominators.
pub fn nullspace_rational(
    rows: usize,
    columns: usize,
    entries: impl IntoIterator<Item = (usize, usize, BigRational)>,
) -> Result<Vec<Vec<BigRational>>, DixonError> {
    let (matrix, _) = clear_rows(rows, columns, entries, &[])?;
    nullspace_integer(&matrix)
}

fn check_rhs(rows: usize, entries: usize) -> Result<(), DixonError> {
    check_cancelled()?;
    if rows != entries {
        return Err(DixonError::RightHandSide { rows, entries });
    }
    Ok(())
}

fn contradiction_system(
    matrix: &SparseIntegerMatrix,
    rhs: &[BigInt],
) -> Result<(SparseIntegerMatrix, Vec<BigInt>), DixonError> {
    let (rows, columns) = matrix.shape();
    let height = columns.checked_add(1).ok_or(DixonError::Storage)?;
    let mut unit = filled(height, BigInt::zero())?;
    unit[columns] = BigInt::one();
    let transpose = matrix.triplets().map(|(i, j, x)| (j, i, x.clone()));
    let last = rhs.iter().enumerate().map(|(i, b)| (columns, i, b.clone()));
    let dual = SparseIntegerMatrix::from_triplets(height, rows, transpose.chain(last))?;
    Ok((dual, unit))
}

fn clear_rows(
    rows: usize,
    columns: usize,
    entries: impl IntoIterator<Item = (usize, usize, BigRational)>,
    rhs: &[BigRational],
) -> Result<(SparseIntegerMatrix, Vec<BigInt>), DixonError> {
    check_cancelled()?;
    let mut scales = filled(rows, BigInt::one())?;
    let mut terms = Vec::new();
    for (row, column, value) in entries {
        if row >= rows || column >= columns {
            return Err(NormalFormError::SparseIndex {
                row,
                column,
                rows,
                columns,
            }
            .into());
        }
        include_denominator(&mut scales[row], &value)?;
        terms.push((row, column, value));
    }
    let mut right = Vec::with_capacity(rhs.len());
    for (scale, value) in scales.iter_mut().zip(rhs) {
        include_denominator(scale, value)?;
        right.push(value.numer() * (&*scale / value.denom()));
    }
    let integers = terms.into_iter().map(|(i, j, value)| {
        let (n, d) = value.into_raw();
        (i, j, n * (&scales[i] / d))
    });
    Ok((
        SparseIntegerMatrix::from_triplets(rows, columns, integers)?,
        right,
    ))
}

fn include_denominator(scale: &mut BigInt, value: &BigRational) -> Result<(), DixonError> {
    check_cancelled()?;
    if value.denom().is_zero() {
        return Err(DixonError::ZeroDenominator);
    }
    if !value.denom().is_one() {
        *scale = integer_lcm(scale, value.denom());
    }
    Ok(())
}

fn filled<T: Clone>(size: usize, value: T) -> Result<Vec<T>, DixonError> {
    let mut buffer = Vec::new();
    buffer
        .try_reserve_exact(size)
        .map_err(|_| DixonError::Storage)?;
    buffer.resize(size, value);
    Ok(buffer)
}

#[cfg(test)]
mod tests;
