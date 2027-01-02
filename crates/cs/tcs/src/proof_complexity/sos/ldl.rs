use num_rational::BigRational;
use num_traits::Signed;
use symrs_algebra::RationalField;
use symrs_algebra::linear::exact_ldl::{LdlMode, factor_ldl};
use symrs_algebra::linear::normal_forms::DenseMatrix;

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
    matrix: Vec<Vec<BigRational>>,
    work: &mut AlgebraWork,
) -> Result<Option<LdlCertificate>, TcsError> {
    let size = matrix.len();
    work.charge(&[size, size, size])?;
    let matrix = DenseMatrix::new(size, size, matrix.into_iter().flatten().collect())
        .map_err(|_| TcsError::LimitExceeded("LDL matrix dimensions"))?;
    let Some(factors) = factor_ldl(&RationalField, &matrix, LdlMode::PositiveSemidefinite)? else {
        return Ok(None);
    };
    let lower = (0..size)
        .map(|i| factors.lower.as_slice()[i * size..i * size + i].to_vec())
        .collect();
    Ok(Some(LdlCertificate {
        lower,
        diagonal: factors.diagonal,
    }))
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
