use num_rational::BigRational;
use num_traits::{Signed, Zero};

use crate::{TcsError, TcsLimits};

use super::super::algebra::{AlgebraWork, rational};

/// An exact factorization `M = L D L^T` with `D >= 0`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LdlCertificate {
    lower: Vec<Vec<BigRational>>,
    diagonal: Vec<BigRational>,
}

impl LdlCertificate {
    /// Assembles a candidate. Row `i` of `lower` contains just its `i` entries
    /// strictly below the unit diagonal of `L`.
    pub fn from_factors(lower: Vec<Vec<BigRational>>, diagonal: Vec<BigRational>) -> Self {
        Self { lower, diagonal }
    }

    /// Returns the strict lower triangle and the diagonal of the factorization.
    pub fn factors(&self) -> (&[Vec<BigRational>], &[BigRational]) {
        (&self.lower, &self.diagonal)
    }

    /// Verifies the exact symmetric matrix reconstruction and nonnegative diagonal.
    ///
    /// # Errors
    /// Returns an error for a nonsquare matrix, malformed coefficient, or exhausted limits.
    pub fn verify(&self, matrix: &[Vec<BigRational>], limits: TcsLimits) -> Result<bool, TcsError> {
        let mut work = AlgebraWork::new(limits);
        Ok(validate(matrix, &mut work)? && self.reconstructs(matrix, &mut work)?)
    }

    pub(super) fn reconstructs(
        &self,
        matrix: &[Vec<BigRational>],
        work: &mut AlgebraWork,
    ) -> Result<bool, TcsError> {
        let size = matrix.len();
        if self.lower.len() != size || self.diagonal.len() != size {
            return Ok(false);
        }
        work.charge(&[size, size, size])?;
        for (i, (row, d)) in self.lower.iter().zip(&self.diagonal).enumerate() {
            if row.len() != i {
                return Ok(false);
            }
            rational(d)?;
            if d.is_negative() {
                return Ok(false);
            }
            for entry in row {
                rational(entry)?;
            }
        }
        for (i, row) in matrix.iter().enumerate() {
            for (j, entry) in row[..=i].iter().enumerate() {
                let mut sum = if i == j {
                    self.diagonal[j].clone()
                } else {
                    &self.diagonal[j] * &self.lower[i][j]
                };
                for k in 0..j {
                    sum += &self.diagonal[k] * &self.lower[i][k] * &self.lower[j][k];
                }
                if &sum != entry {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }
}

/// Finds an exact LDL certificate, including singular PSD matrices.
/// `None` means the matrix is not symmetric positive semidefinite.
///
/// # Errors
/// Returns an error for a nonsquare matrix, malformed coefficient, or exhausted limits.
pub fn certify_psd(
    matrix: &[Vec<BigRational>],
    limits: TcsLimits,
) -> Result<Option<LdlCertificate>, TcsError> {
    let mut work = AlgebraWork::new(limits);
    if !validate(matrix, &mut work)? {
        return Ok(None);
    }
    factor_symmetric(matrix.to_vec(), &mut work)
}

pub(super) fn factor_symmetric(
    mut lower: Vec<Vec<BigRational>>,
    work: &mut AlgebraWork,
) -> Result<Option<LdlCertificate>, TcsError> {
    let size = lower.len();
    work.charge(&[size, size, size])?;
    let mut diagonal = Vec::with_capacity(size);
    for k in 0..size {
        let pivot = lower[k][k].clone();
        let trailing = &mut lower[k + 1..];
        if pivot.is_negative() || (pivot.is_zero() && trailing.iter().any(|row| !row[k].is_zero()))
        {
            return Ok(None);
        }
        if !pivot.is_zero() {
            for row in &mut *trailing {
                row[k] /= &pivot;
            }
            for i in k + 1..size {
                let (above, current) = lower.split_at_mut(i);
                let row = &mut current[0];
                let scale = &row[k] * &pivot;
                for (entry, other) in row[k + 1..i].iter_mut().zip(&above[k + 1..]) {
                    *entry -= &scale * &other[k];
                }
                let correction = scale * &row[k];
                row[i] -= correction;
            }
        }
        diagonal.push(pivot);
    }
    for (i, row) in lower.iter_mut().enumerate() {
        row.truncate(i);
    }
    Ok(Some(LdlCertificate { lower, diagonal }))
}

fn validate(matrix: &[Vec<BigRational>], work: &mut AlgebraWork) -> Result<bool, TcsError> {
    let size = matrix.len();
    work.states(size)?;
    work.matrix(size, size)?;
    work.charge(&[size, size])?;
    if matrix.iter().any(|row| row.len() != size) {
        return Err(TcsError::InvalidInput("LDL matrix must be square"));
    }
    for entry in matrix.iter().flatten() {
        rational(entry)?;
    }
    Ok(matrix.iter().enumerate().all(|(i, row)| {
        row[..i]
            .iter()
            .enumerate()
            .all(|(j, entry)| entry == &matrix[j][i])
    }))
}
