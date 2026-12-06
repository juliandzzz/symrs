//! Bounded exact rational linear algebra and univariate polynomial arithmetic.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};

use super::{RurError, RurLimits, RurResource, resource_error};

pub(super) type Matrix = Vec<Vec<BigRational>>;
pub(super) struct ExactWork {
    pub(super) limits: RurLimits,
    pub(super) operations: usize,
}
impl ExactWork {
    pub(super) fn new(limits: RurLimits) -> Self {
        Self {
            limits,
            operations: 0,
        }
    }
    pub(super) fn bump(&mut self) -> Result<(), RurError> {
        self.operations = self.operations.checked_add(1).ok_or_else(|| {
            resource_error(
                RurResource::ExactOperations,
                self.limits.max_exact_operations,
            )
        })?;
        if self.operations > self.limits.max_exact_operations {
            return Err(resource_error(
                RurResource::ExactOperations,
                self.limits.max_exact_operations,
            ));
        }
        Ok(())
    }
    pub(super) fn check_rational(&self, value: &BigRational) -> Result<(), RurError> {
        if value.numer().bits().max(value.denom().bits())
            > self.limits.groebner.max_coefficient_bits
        {
            return Err(RurError::ResourceLimit {
                resource: RurResource::CoefficientBits,
                limit: self.limits.groebner.max_coefficient_bits,
            });
        }
        Ok(())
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

pub(super) fn build_trace_form(
    basis_matrices: &[Matrix],
    traces: &[BigRational],
    work: &mut ExactWork,
) -> Result<Matrix, RurError> {
    let dimension = basis_matrices.len();
    let mut form = zero_matrix(dimension);
    for left in 0..dimension {
        for right in 0..dimension {
            for basis in 0..dimension {
                let value = &basis_matrices[left][basis][right];
                if value.is_zero() || traces[basis].is_zero() {
                    continue;
                }
                work.bump()?;
                form[left][right] += value * &traces[basis];
                work.check_rational(&form[left][right])?;
            }
        }
    }
    Ok(form)
}

pub(super) fn matrix_trace(matrix: &Matrix) -> BigRational {
    matrix
        .iter()
        .enumerate()
        .fold(BigRational::zero(), |trace, (i, row)| trace + &row[i])
}

pub(super) fn matrix_rank(mut matrix: Matrix, work: &mut ExactWork) -> Result<usize, RurError> {
    let size = matrix.len();
    let mut rank = 0;
    for column in 0..size {
        let Some(pivot) = (rank..size).find(|row| !matrix[*row][column].is_zero()) else {
            continue;
        };
        matrix.swap(rank, pivot);
        let pivot_value = matrix[rank][column].clone();
        for row in rank + 1..size {
            if matrix[row][column].is_zero() {
                continue;
            }
            let factor = &matrix[row][column] / &pivot_value;
            work.check_rational(&factor)?;
            for entry in column + 1..size {
                if matrix[rank][entry].is_zero() {
                    continue;
                }
                work.bump()?;
                let pivot_entry = matrix[rank][entry].clone();
                matrix[row][entry] -= &factor * pivot_entry;
                work.check_rational(&matrix[row][entry])?;
            }
            matrix[row][column] = BigRational::zero();
        }
        rank += 1;
        if rank == size {
            break;
        }
    }
    Ok(rank)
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

pub(super) fn columns_to_matrix(columns: &[Vec<BigRational>], dimension: usize) -> Matrix {
    let mut matrix = zero_matrix(dimension);
    for (column, values) in columns.iter().enumerate() {
        for (row, value) in values.iter().enumerate() {
            matrix[row][column] = value.clone();
        }
    }
    matrix
}

pub(super) fn solve_square(
    matrix: &Matrix,
    rhs: &[BigRational],
    work: &mut ExactWork,
) -> Result<Option<Vec<BigRational>>, RurError> {
    let dimension = matrix.len();
    let mut augmented = matrix
        .iter()
        .zip(rhs)
        .map(|(row, value)| {
            let mut r = row.clone();
            r.push(value.clone());
            r
        })
        .collect::<Vec<_>>();
    for column in 0..dimension {
        let Some(pivot) = (column..dimension).find(|row| !augmented[*row][column].is_zero()) else {
            return Ok(None);
        };
        augmented.swap(column, pivot);
        let pivot_value = augmented[column][column].clone();
        for entry in augmented[column].iter_mut().skip(column + 1) {
            work.bump()?;
            *entry /= &pivot_value;
            work.check_rational(entry)?;
        }
        augmented[column][column] = BigRational::one();
        for row in 0..dimension {
            if row == column || augmented[row][column].is_zero() {
                continue;
            }
            let factor = augmented[row][column].clone();
            for entry in column + 1..=dimension {
                if augmented[column][entry].is_zero() {
                    continue;
                }
                work.bump()?;
                let pivot_entry = augmented[column][entry].clone();
                augmented[row][entry] -= &factor * pivot_entry;
                work.check_rational(&augmented[row][entry])?;
            }
            augmented[row][column] = BigRational::zero();
        }
    }
    Ok(Some(
        augmented
            .into_iter()
            .map(|row| row[dimension].clone())
            .collect(),
    ))
}

pub(super) fn characteristic_polynomial(
    matrix: &Matrix,
    work: &mut ExactWork,
) -> Result<Vec<BigRational>, RurError> {
    let dimension = matrix.len();
    let mut power = identity_matrix(dimension);
    let mut traces = Vec::with_capacity(dimension);
    for _ in 0..dimension {
        power = matrix_multiply(matrix, &power, work)?;
        traces.push(matrix_trace(&power));
    }
    let mut descending = vec![BigRational::one()];
    for degree in 1..=dimension {
        let mut sum = BigRational::zero();
        for p in 1..=degree {
            work.bump()?;
            sum += &descending[degree - p] * &traces[p - 1];
            work.check_rational(&sum)?;
        }
        let coefficient = -sum / BigRational::from_integer(BigInt::from(degree));
        work.check_rational(&coefficient)?;
        descending.push(coefficient);
    }
    descending.reverse();
    Ok(descending)
}

pub(super) fn is_square_free(
    coefficients: &[BigRational],
    work: &mut ExactWork,
) -> Result<bool, RurError> {
    let mut derivative = Vec::with_capacity(coefficients.len().saturating_sub(1));
    for (power, coefficient) in coefficients.iter().enumerate().skip(1) {
        work.bump()?;
        let value = coefficient * BigRational::from_integer(BigInt::from(power));
        work.check_rational(&value)?;
        derivative.push(value);
    }
    trim_polynomial(&mut derivative);
    let mut left = coefficients.to_vec();
    let mut right = derivative;
    while !right.is_empty() {
        let remainder = polynomial_remainder(&left, &right, work)?;
        left = right;
        right = remainder;
    }
    Ok(left.len() == 1)
}

fn polynomial_remainder(
    dividend: &[BigRational],
    divisor: &[BigRational],
    work: &mut ExactWork,
) -> Result<Vec<BigRational>, RurError> {
    let mut remainder = dividend.to_vec();
    trim_polynomial(&mut remainder);
    if divisor.is_empty() {
        return Err(RurError::InvariantViolation(
            "polynomial remainder divided by zero",
        ));
    }
    while remainder.len() >= divisor.len() && !remainder.is_empty() {
        let offset = remainder.len() - divisor.len();
        let factor = &remainder[remainder.len() - 1] / divisor.last().expect("nonempty divisor");
        work.check_rational(&factor)?;
        for (power, coefficient) in divisor.iter().enumerate() {
            work.bump()?;
            remainder[offset + power] -= &factor * coefficient;
            work.check_rational(&remainder[offset + power])?;
        }
        trim_polynomial(&mut remainder);
    }
    Ok(remainder)
}
fn trim_polynomial(polynomial: &mut Vec<BigRational>) {
    while polynomial
        .last()
        .is_some_and(|coefficient| coefficient.is_zero())
    {
        polynomial.pop();
    }
}
