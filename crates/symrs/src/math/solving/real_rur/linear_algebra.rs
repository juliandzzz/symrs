//! Bounded exact rational linear algebra and univariate polynomial arithmetic.

use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::{
    linear::{
        CheckedRational, FieldRing, MatrixField, charpoly, dense_modular, exact_field::FieldError,
        normal_forms::DenseMatrix,
    },
    rational::univariate_prs::PrsMeter,
};
use symrs_core::WorkGuard;

use super::{RurError, RurLimits, RurResource, resource_error};

pub(super) type Matrix = Vec<Vec<BigRational>>;
pub(super) struct ExactWork {
    pub(super) limits: RurLimits,
    pub(super) operations: WorkGuard,
}
impl ExactWork {
    pub(super) fn new(limits: RurLimits) -> Self {
        Self {
            limits,
            operations: WorkGuard::with_limit(Some(limits.max_exact_operations)),
        }
    }
    pub(super) fn bump(&mut self) -> Result<(), RurError> {
        self.step(1)
    }

    pub(super) fn check_rational(&self, value: &BigRational) -> Result<(), RurError> {
        self.check_bits(value.numer().bits().max(value.denom().bits()))
    }

    pub(super) fn unbounded_arithmetic(&self) -> bool {
        self.limits.max_exact_operations == usize::MAX && !self.height_bounded()
    }

    pub(super) fn field(&mut self) -> impl MatrixField<BigRational, Error = RurError> {
        CheckedRational::new(move |value| {
            self.bump()?;
            self.check_rational(value)
        })
    }
}

impl PrsMeter for ExactWork {
    type Error = RurError;

    fn step(&mut self, count: usize) -> Result<(), RurError> {
        self.operations.charge(count).map_err(|error| {
            error.into_error(|limit| resource_error(RurResource::ExactOperations, limit))
        })
    }

    fn check_bits(&self, bits: u64) -> Result<(), RurError> {
        let limit = self.limits.groebner.max_coefficient_bits;
        if bits > limit {
            return Err(RurError::ResourceLimit {
                resource: RurResource::CoefficientBits,
                limit,
            });
        }
        Ok(())
    }

    fn height_bounded(&self) -> bool {
        self.limits.groebner.max_coefficient_bits != u64::MAX
    }
}

impl From<FieldError<RurError>> for RurError {
    fn from(error: FieldError<RurError>) -> Self {
        match error {
            FieldError::Cancelled(e) => Self::Cancelled(e),
            FieldError::Arithmetic(e) => e,
            FieldError::Shape(e) => Self::Shape(e),
            FieldError::NonUnit => {
                Self::InvariantViolation("a nonzero rational pivot had no inverse")
            }
        }
    }
}

pub(super) fn zero_matrix(size: usize) -> Matrix {
    vec![vec![BigRational::zero(); size]; size]
}
pub(super) fn identity_matrix(size: usize) -> Matrix {
    let mut matrix = zero_matrix(size);
    for (i, row) in matrix.iter_mut().enumerate() {
        row[i] = BigRational::one();
    }
    matrix
}

pub(super) fn matrix_multiply(
    left: &Matrix,
    right: &Matrix,
    work: &mut ExactWork,
) -> Result<Matrix, RurError> {
    let size = left.len();
    let mut result = zero_matrix(size);
    for row in 0..size {
        crate::check_cancelled()?;
        for inner in 0..size {
            if left[row][inner].is_zero() {
                continue;
            }
            for column in 0..size {
                if right[inner][column].is_zero() {
                    continue;
                }
                work.bump()?;
                result[row][column] += &left[row][inner] * &right[inner][column];
                work.check_rational(&result[row][column])?;
            }
        }
    }
    Ok(result)
}

pub(super) fn matrix_vector(
    matrix: &Matrix,
    vector: &[BigRational],
    work: &mut ExactWork,
) -> Result<Vec<BigRational>, RurError> {
    let mut result = vec![BigRational::zero(); matrix.len()];
    for (row, entries) in matrix.iter().enumerate() {
        crate::check_cancelled()?;
        for (column, value) in entries.iter().enumerate() {
            if value.is_zero() || vector[column].is_zero() {
                continue;
            }
            work.bump()?;
            result[row] += value * &vector[column];
            work.check_rational(&result[row])?;
        }
    }
    Ok(result)
}

pub(super) fn trace_pairing_rank(
    basis_matrices: &[Matrix],
    traces: &[BigRational],
    work: &mut ExactWork,
) -> Result<usize, RurError> {
    let dimension = basis_matrices.len();
    let mut form = DenseMatrix::from_fn(dimension, dimension, |_, _| BigRational::zero())?;
    for left in 0..dimension {
        crate::check_cancelled()?;
        for right in 0..dimension {
            for basis in 0..dimension {
                let value = &basis_matrices[left][basis][right];
                if value.is_zero() || traces[basis].is_zero() {
                    continue;
                }
                work.bump()?;
                form[(left, right)] += value * &traces[basis];
                work.check_rational(&form[(left, right)])?;
            }
        }
    }
    if work.unbounded_arithmetic() {
        let reduced = dense_modular::rref_rational(&form)?.ok_or(RurError::InvariantViolation(
            "the trace pairing rank could not be certified",
        ))?;
        Ok(reduced.pivots.len())
    } else {
        Ok(work.field().rank(&form)?)
    }
}

pub(super) fn matrix_trace(matrix: &Matrix) -> BigRational {
    matrix
        .iter()
        .enumerate()
        .fold(BigRational::zero(), |trace, (i, row)| trace + &row[i])
}

pub(super) fn add_scaled_matrix(
    destination: &mut Matrix,
    source: &Matrix,
    scale: &BigRational,
    work: &mut ExactWork,
) -> Result<(), RurError> {
    if scale.is_zero() {
        return Ok(());
    }
    for row in 0..destination.len() {
        crate::check_cancelled()?;
        for column in 0..destination.len() {
            if source[row][column].is_zero() {
                continue;
            }
            work.bump()?;
            destination[row][column] += scale * &source[row][column];
            work.check_rational(&destination[row][column])?;
        }
    }
    Ok(())
}

/// Convert descending Berkowitz coefficients to increasing powers of the RUR parameter.
pub(super) fn characteristic_coefficients(
    matrix: &Matrix,
    work: &mut ExactWork,
) -> Result<Vec<BigRational>, RurError> {
    let dense = DenseMatrix::from_fn(matrix.len(), matrix.len(), |i, j| matrix[i][j].clone())?;
    let mut coefficients =
        charpoly::characteristic_polynomial_with(&FieldRing(&work.field()), &dense)?.ok_or(
            RurError::InvariantViolation("nonsquare multiplication matrix"),
        )?;
    coefficients.reverse();
    Ok(coefficients)
}
