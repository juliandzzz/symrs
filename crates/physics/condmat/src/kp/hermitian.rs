//! Coordinates of Hermitian matrices and electronic similarity actions.

use std::cmp::Ordering;

use num_rational::BigRational;
use num_traits::Zero;
use symrs_algebra::complex_exact::{GaussianRational, GaussianRationalError};

use super::linear::Row;

pub(super) type Matrix = Vec<Vec<GaussianRational>>;

pub(super) fn scalar_unitary_norm(electronic: &Matrix) -> Option<BigRational> {
    let norm: BigRational = electronic[0]
        .iter()
        .map(GaussianRational::norm_squared)
        .sum();
    if norm.is_zero() {
        return None;
    }
    for (i, row) in electronic.iter().enumerate().skip(1) {
        let row_norm: BigRational = row.iter().map(GaussianRational::norm_squared).sum();
        if row_norm != norm
            || electronic[..i]
                .iter()
                .any(|other| !hermitian_dot(row, other).is_zero())
        {
            return None;
        }
    }
    Some(norm)
}

pub(super) fn electronic_rows(electronic: &Matrix, conjugate: bool) -> Vec<Row> {
    let adjoint_rows: Matrix = electronic
        .iter()
        .map(|row| row.iter().map(GaussianRational::conjugate).collect())
        .collect();
    let bands = electronic.len();
    (0..bands * bands)
        .map(|target| {
            let (row, column) = (target / bands, target % bands);
            let real_coordinate = row <= column;
            let left = &electronic[row.min(column)];
            let right = &adjoint_rows[row.max(column)];
            (0..bands * bands)
                .filter_map(|source| {
                    let (i, j) = (source / bands, source % bands);
                    let image = basis_image_entry(left, right, i, j, conjugate);
                    let value = if real_coordinate {
                        image.real_part()
                    } else {
                        image.imaginary_part()
                    };
                    (!value.is_zero()).then(|| (source, value.clone()))
                })
                .collect()
        })
        .collect()
}

pub(super) fn from_coordinates(
    coordinates: &[BigRational],
    bands: usize,
) -> Result<Matrix, GaussianRationalError> {
    let mut matrix = zero_matrix(bands);
    for row in 0..bands {
        matrix[row][row] = GaussianRational::from_rational(coordinates[row * bands + row].clone())?;
        for column in (row + 1)..bands {
            let entry = GaussianRational::new(
                coordinates[row * bands + column].clone(),
                coordinates[column * bands + row].clone(),
            )?;
            matrix[column][row] = entry.conjugate();
            matrix[row][column] = entry;
        }
    }
    Ok(matrix)
}

pub(super) fn similarity(electronic: &Matrix, matrix: &Matrix, conjugate: bool) -> Matrix {
    electronic
        .iter()
        .map(|row| {
            let mut left = vec![GaussianRational::zero(); row.len()];
            for (factor, coefficients) in row.iter().zip(matrix) {
                for (sum, coefficient) in left.iter_mut().zip(coefficients) {
                    let coefficient = if conjugate {
                        coefficient.conjugate()
                    } else {
                        coefficient.clone()
                    };
                    *sum = sum.clone() + factor.clone() * coefficient;
                }
            }
            electronic
                .iter()
                .map(|other| hermitian_dot(&left, other))
                .collect()
        })
        .collect()
}

pub(super) fn zero_matrix(bands: usize) -> Matrix {
    vec![vec![GaussianRational::zero(); bands]; bands]
}

pub(super) fn add_scaled(target: &mut Matrix, source: &Matrix, factor: &GaussianRational) {
    for (target, source) in target.iter_mut().zip(source) {
        for (target, source) in target.iter_mut().zip(source) {
            *target = target.clone() + factor.clone() * source.clone();
        }
    }
}

fn hermitian_dot(left: &[GaussianRational], right: &[GaussianRational]) -> GaussianRational {
    left.iter()
        .zip(right)
        .fold(GaussianRational::zero(), |sum, (a, b)| {
            sum + a.clone() * b.conjugate()
        })
}

fn basis_image_entry(
    left: &[GaussianRational],
    right: &[GaussianRational],
    i: usize,
    j: usize,
    conjugate: bool,
) -> GaussianRational {
    let outer = |a: usize, b: usize| left[a].clone() * right[b].clone();
    // Upper-triangle coordinates are real parts and their transposes encode imaginary parts.
    match i.cmp(&j) {
        Ordering::Equal => outer(i, j),
        Ordering::Less => outer(i, j) + outer(j, i),
        Ordering::Greater => {
            let difference = outer(j, i) - outer(i, j);
            let image = GaussianRational::imaginary_unit() * difference;
            if conjugate { -image } else { image }
        }
    }
}
