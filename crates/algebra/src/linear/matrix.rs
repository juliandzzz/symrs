//! Exact matrix algebra over the rational-function field Q(x_1, ..., x_n).

use std::collections::HashSet;
use std::ops::Index;

use thiserror::Error;

use crate::rational_function::{
    RationalFunctionError, exact_quotient, multiply_polynomials, subtract_polynomials,
};
use crate::{Polynomial, RationalFunction};

/// A compact row-major matrix over Q(x_1, ..., x_n).
///
/// Entries are canonical rational-function field values. Matrix operations
/// are algebraic; source-expression domain holes are not represented here.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RationalFunctionMatrix {
    rows: usize,
    columns: usize,
    entries: Vec<RationalFunction>,
}

/// Errors returned by exact rational-function matrix operations.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum RationalFunctionMatrixError {
    /// The requested dimensions overflow the addressable entry count.
    #[error("matrix dimensions {rows}x{columns} overflow addressable storage")]
    DimensionOverflow { rows: usize, columns: usize },
    /// The row-major entry count does not match the declared dimensions.
    #[error("matrix dimensions {rows}x{columns} require {expected} entries, got {actual}")]
    EntryCountMismatch {
        rows: usize,
        columns: usize,
        expected: usize,
        actual: usize,
    },
    /// Rows supplied to from_rows have unequal lengths.
    #[error("matrix row {row} has {actual} columns, expected {expected}")]
    RaggedRows {
        row: usize,
        expected: usize,
        actual: usize,
    },
    /// Elementwise addition requires identical shapes.
    #[error(
        "matrix addition requires equal shapes, got {left_rows}x{left_columns} and {right_rows}x{right_columns}"
    )]
    ShapeMismatch {
        left_rows: usize,
        left_columns: usize,
        right_rows: usize,
        right_columns: usize,
    },
    /// Matrix product dimensions are incompatible.
    #[error(
        "matrix product dimensions {left_rows}x{left_columns} and {right_rows}x{right_columns} are incompatible"
    )]
    MultiplicationShapeMismatch {
        left_rows: usize,
        left_columns: usize,
        right_rows: usize,
        right_columns: usize,
    },
    /// A right-hand side must have one row per equation.
    #[error("right-hand side has {actual_rows} rows, expected {expected_rows}")]
    RightHandSideRowMismatch {
        expected_rows: usize,
        actual_rows: usize,
    },
    /// The operation is defined only for square matrices.
    #[error("operation requires a square matrix, got {rows}x{columns}")]
    NotSquare { rows: usize, columns: usize },
    /// The coefficient matrix is singular over the rational-function field.
    #[error("matrix is singular over the rational-function field")]
    Singular,
    /// Exact scalar arithmetic failed.
    #[error(transparent)]
    RationalFunction(#[from] RationalFunctionError),
}

impl RationalFunctionMatrix {
    /// Creates a matrix from row-major entries and explicit dimensions.
    pub fn new(
        rows: usize,
        columns: usize,
        entries: Vec<RationalFunction>,
    ) -> Result<Self, RationalFunctionMatrixError> {
        let expected = rows
            .checked_mul(columns)
            .ok_or(RationalFunctionMatrixError::DimensionOverflow { rows, columns })?;
        if entries.len() != expected {
            return Err(RationalFunctionMatrixError::EntryCountMismatch {
                rows,
                columns,
                expected,
                actual: entries.len(),
            });
        }
        Ok(Self {
            rows,
            columns,
            entries,
        })
    }

    /// Creates a matrix from rows. An empty outer vector is the 0x0 matrix;
    /// use new with explicit dimensions to retain columns for zero rows.
    pub fn from_rows(
        rows: Vec<Vec<RationalFunction>>,
    ) -> Result<Self, RationalFunctionMatrixError> {
        let row_count = rows.len();
        let column_count = rows.first().map_or(0, Vec::len);
        for (row, entries) in rows.iter().enumerate() {
            if entries.len() != column_count {
                return Err(RationalFunctionMatrixError::RaggedRows {
                    row,
                    expected: column_count,
                    actual: entries.len(),
                });
            }
        }
        Self::new(
            row_count,
            column_count,
            rows.into_iter().flatten().collect(),
        )
    }

    /// Creates a zero matrix of the requested shape.
    pub fn zeros(rows: usize, columns: usize) -> Result<Self, RationalFunctionMatrixError> {
        let count = rows
            .checked_mul(columns)
            .ok_or(RationalFunctionMatrixError::DimensionOverflow { rows, columns })?;
        Self::new(rows, columns, vec![RationalFunction::zero(); count])
    }

    /// Creates the identity matrix of the requested order.
    pub fn identity(size: usize) -> Result<Self, RationalFunctionMatrixError> {
        let mut result = Self::zeros(size, size)?;
        for diagonal in 0..size {
            result.entries[diagonal * size + diagonal] = RationalFunction::one();
        }
        Ok(result)
    }

    /// Returns the number of rows.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Returns the number of columns.
    pub fn columns(&self) -> usize {
        self.columns
    }

    /// Returns the shape as (rows, columns).
    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.columns)
    }

    /// Returns the row-major entries.
    pub fn entries(&self) -> &[RationalFunction] {
        &self.entries
    }

    /// Returns an entry, or None when either index is out of range.
    pub fn get(&self, row: usize, column: usize) -> Option<&RationalFunction> {
        if row >= self.rows || column >= self.columns {
            return None;
        }
        self.entries.get(row * self.columns + column)
    }

    /// Iterates over matrix rows as borrowed slices.
    pub fn iter_rows(
        &self,
    ) -> impl ExactSizeIterator<Item = &[RationalFunction]> + DoubleEndedIterator {
        (0..self.rows).map(move |row| {
            let start = row * self.columns;
            &self.entries[start..start + self.columns]
        })
    }

    /// Adds matrices of equal shape over Q(x_1, ..., x_n).
    pub fn add(&self, other: &Self) -> Result<Self, RationalFunctionMatrixError> {
        if self.shape() != other.shape() {
            return Err(RationalFunctionMatrixError::ShapeMismatch {
                left_rows: self.rows,
                left_columns: self.columns,
                right_rows: other.rows,
                right_columns: other.columns,
            });
        }
        let entries = self
            .entries
            .iter()
            .zip(&other.entries)
            .map(|(left, right)| left.add(right))
            .collect::<Result<Vec<_>, _>>()?;
        Self::new(self.rows, self.columns, entries)
    }

    /// Subtracts matrices of equal shape over Q(x_1, ..., x_n).
    pub fn sub(&self, other: &Self) -> Result<Self, RationalFunctionMatrixError> {
        if self.shape() != other.shape() {
            return Err(RationalFunctionMatrixError::ShapeMismatch {
                left_rows: self.rows,
                left_columns: self.columns,
                right_rows: other.rows,
                right_columns: other.columns,
            });
        }
        let entries = self
            .entries
            .iter()
            .zip(&other.entries)
            .map(|(left, right)| left.sub(right))
            .collect::<Result<Vec<_>, _>>()?;
        Self::new(self.rows, self.columns, entries)
    }

    /// Multiplies compatible rectangular matrices over the rational-function field.
    pub fn mul(&self, other: &Self) -> Result<Self, RationalFunctionMatrixError> {
        if self.columns != other.rows {
            return Err(RationalFunctionMatrixError::MultiplicationShapeMismatch {
                left_rows: self.rows,
                left_columns: self.columns,
                right_rows: other.rows,
                right_columns: other.columns,
            });
        }
        let mut result = Self::zeros(self.rows, other.columns)?;
        for (row, left_row) in self.iter_rows().enumerate() {
            for (left, right_row) in left_row.iter().zip(other.iter_rows()) {
                if left.is_zero() {
                    continue;
                }
                for (column, right) in right_row.iter().enumerate() {
                    if right.is_zero() {
                        continue;
                    }
                    let product = left.mul(right)?;
                    let index = row * other.columns + column;
                    result.entries[index] = result.entries[index].add(&product)?;
                }
            }
        }
        Ok(result)
    }

    /// Transposes this matrix.
    pub fn transpose(&self) -> Result<Self, RationalFunctionMatrixError> {
        let mut result = Self::zeros(self.columns, self.rows)?;
        for (row, entries) in self.iter_rows().enumerate() {
            for (column, entry) in entries.iter().enumerate() {
                result.entries[column * self.rows + row] = entry.clone();
            }
        }
        Ok(result)
    }

    /// Computes the exact determinant over Q(x_1, ..., x_n).
    ///
    /// Polynomial-entry matrices use fraction-free Bareiss elimination over
    /// Q[x_1, ..., x_n]. Other matrices use field Gaussian elimination. The
    /// determinant of the 0x0 matrix is one.
    pub fn determinant(&self) -> Result<RationalFunction, RationalFunctionMatrixError> {
        self.ensure_square()?;
        if self.rows == 0 {
            return Ok(RationalFunction::one());
        }
        if self.has_polynomial_entries() {
            self.determinant_bareiss()
        } else {
            self.determinant_field()
        }
    }

    /// Computes rank over the rational-function field, not at a specialization.
    pub fn rank(&self) -> Result<usize, RationalFunctionMatrixError> {
        let (_, pivot_columns) = self.reduced_row_echelon_form()?;
        Ok(pivot_columns.len())
    }

    /// Returns a nullspace basis as a matrix whose columns are basis vectors.
    /// Its column count equals columns() - rank().
    pub fn nullspace_basis(&self) -> Result<Self, RationalFunctionMatrixError> {
        let (rref, pivot_columns) = self.reduced_row_echelon_form()?;
        let pivot_set = pivot_columns.iter().copied().collect::<HashSet<_>>();
        let free_columns = (0..self.columns)
            .filter(|column| !pivot_set.contains(column))
            .collect::<Vec<_>>();
        let basis_columns = free_columns.len();
        let count = self.columns.checked_mul(basis_columns).ok_or(
            RationalFunctionMatrixError::DimensionOverflow {
                rows: self.columns,
                columns: basis_columns,
            },
        )?;
        let mut entries = vec![RationalFunction::zero(); count];
        for (basis_column, free_column) in free_columns.iter().copied().enumerate() {
            entries[free_column * basis_columns + basis_column] = RationalFunction::one();
            for (pivot_row, pivot_column) in pivot_columns.iter().copied().enumerate() {
                entries[pivot_column * basis_columns + basis_column] =
                    rref[pivot_row][free_column].neg();
            }
        }
        Self::new(self.columns, basis_columns, entries)
    }

    /// Solves self * X = rhs when self is a nonsingular square matrix.
    /// Multiple right-hand-side columns are supported.
    pub fn solve(&self, rhs: &Self) -> Result<Self, RationalFunctionMatrixError> {
        self.ensure_square()?;
        if rhs.rows != self.rows {
            return Err(RationalFunctionMatrixError::RightHandSideRowMismatch {
                expected_rows: self.rows,
                actual_rows: rhs.rows,
            });
        }
        if self.has_polynomial_entries() && rhs.has_polynomial_entries() {
            self.solve_bareiss(rhs)
        } else {
            self.solve_field(rhs)
        }
    }

    /// Computes the inverse of a nonsingular square matrix over the field.
    pub fn inverse(&self) -> Result<Self, RationalFunctionMatrixError> {
        self.ensure_square()?;
        self.solve(&Self::identity(self.rows)?)
    }

    fn ensure_square(&self) -> Result<(), RationalFunctionMatrixError> {
        if self.rows == self.columns {
            Ok(())
        } else {
            Err(RationalFunctionMatrixError::NotSquare {
                rows: self.rows,
                columns: self.columns,
            })
        }
    }

    fn has_polynomial_entries(&self) -> bool {
        let one = Polynomial::one();
        self.entries.iter().all(|entry| entry.denominator() == &one)
    }

    fn polynomial_entries(&self) -> Result<Vec<Polynomial>, RationalFunctionMatrixError> {
        self.entries
            .iter()
            .map(|entry| Ok(entry.to_polynomial()?))
            .collect()
    }

    fn determinant_bareiss(&self) -> Result<RationalFunction, RationalFunctionMatrixError> {
        self.determinant_bareiss_profile(None)
    }

    fn determinant_bareiss_profile(
        &self,
        mut growth: Option<&mut Vec<usize>>,
    ) -> Result<RationalFunction, RationalFunctionMatrixError> {
        let size = self.rows;
        let mut entries = self.polynomial_entries()?;
        let mut previous_pivot = Polynomial::one();
        let mut odd_row_swaps = false;
        if let Some(profile) = growth.as_mut() {
            profile.push(entries.iter().map(Polynomial::term_count).sum());
        }

        for pivot_index in 0..size - 1 {
            let Some(pivot_row) =
                (pivot_index..size).find(|&row| !entries[row * size + pivot_index].is_zero())
            else {
                return Ok(RationalFunction::zero());
            };
            if pivot_row != pivot_index {
                for column in 0..size {
                    entries.swap(pivot_index * size + column, pivot_row * size + column);
                }
                odd_row_swaps = !odd_row_swaps;
            }

            let pivot = entries[pivot_index * size + pivot_index].clone();
            for row in pivot_index + 1..size {
                let below_pivot = entries[row * size + pivot_index].clone();
                for column in pivot_index + 1..size {
                    let diagonal_product =
                        multiply_polynomials(&entries[row * size + column], &pivot)?;
                    let cross_product =
                        multiply_polynomials(&below_pivot, &entries[pivot_index * size + column])?;
                    let numerator = subtract_polynomials(&diagonal_product, &cross_product)?;
                    entries[row * size + column] = exact_quotient(&numerator, &previous_pivot)?;
                }
                entries[row * size + pivot_index] = Polynomial::zero();
            }
            previous_pivot = pivot;
            if let Some(profile) = growth.as_mut() {
                profile.push(entries.iter().map(Polynomial::term_count).sum());
            }
        }

        let determinant = RationalFunction::from_polynomial(entries[size * size - 1].clone());
        Ok(if odd_row_swaps {
            determinant.neg()
        } else {
            determinant
        })
    }

    fn determinant_field(&self) -> Result<RationalFunction, RationalFunctionMatrixError> {
        self.determinant_field_profile(None)
    }

    fn determinant_field_profile(
        &self,
        mut growth: Option<&mut Vec<usize>>,
    ) -> Result<RationalFunction, RationalFunctionMatrixError> {
        let size = self.rows;
        let mut entries = self.entries.clone();
        let mut determinant = RationalFunction::one();
        let mut odd_row_swaps = false;
        if let Some(profile) = growth.as_mut() {
            profile.push(rational_matrix_term_count(&entries));
        }

        for pivot_index in 0..size {
            let Some(pivot_row) =
                (pivot_index..size).find(|&row| !entries[row * size + pivot_index].is_zero())
            else {
                return Ok(RationalFunction::zero());
            };
            if pivot_row != pivot_index {
                for column in 0..size {
                    entries.swap(pivot_index * size + column, pivot_row * size + column);
                }
                odd_row_swaps = !odd_row_swaps;
            }

            let pivot = entries[pivot_index * size + pivot_index].clone();
            determinant = determinant.mul(&pivot)?;
            for row in pivot_index + 1..size {
                let below_pivot = entries[row * size + pivot_index].clone();
                if below_pivot.is_zero() {
                    continue;
                }
                let factor = below_pivot.div(&pivot)?;
                for column in pivot_index + 1..size {
                    let product = factor.mul(&entries[pivot_index * size + column])?;
                    let index = row * size + column;
                    entries[index] = entries[index].sub(&product)?;
                }
                entries[row * size + pivot_index] = RationalFunction::zero();
            }
            if let Some(profile) = growth.as_mut() {
                profile.push(rational_matrix_term_count(&entries));
            }
        }

        Ok(if odd_row_swaps {
            determinant.neg()
        } else {
            determinant
        })
    }

    fn solve_bareiss(&self, rhs: &Self) -> Result<Self, RationalFunctionMatrixError> {
        let size = self.rows;
        if size == 0 {
            return Self::zeros(0, rhs.columns);
        }

        let mut coefficients = self.polynomial_entries()?;
        let mut values = rhs.polynomial_entries()?;
        let mut previous_pivot = Polynomial::one();

        for pivot_index in 0..size {
            let Some(pivot_row) =
                (pivot_index..size).find(|&row| !coefficients[row * size + pivot_index].is_zero())
            else {
                return Err(RationalFunctionMatrixError::Singular);
            };
            if pivot_row != pivot_index {
                for column in 0..size {
                    coefficients.swap(pivot_index * size + column, pivot_row * size + column);
                }
                for column in 0..rhs.columns {
                    values.swap(
                        pivot_index * rhs.columns + column,
                        pivot_row * rhs.columns + column,
                    );
                }
            }

            let pivot = coefficients[pivot_index * size + pivot_index].clone();
            for row in pivot_index + 1..size {
                let below_pivot = coefficients[row * size + pivot_index].clone();
                for column in pivot_index + 1..size {
                    let diagonal_product =
                        multiply_polynomials(&coefficients[row * size + column], &pivot)?;
                    let cross_product = multiply_polynomials(
                        &below_pivot,
                        &coefficients[pivot_index * size + column],
                    )?;
                    let numerator = subtract_polynomials(&diagonal_product, &cross_product)?;
                    coefficients[row * size + column] =
                        exact_quotient(&numerator, &previous_pivot)?;
                }
                for column in 0..rhs.columns {
                    let diagonal_product =
                        multiply_polynomials(&values[row * rhs.columns + column], &pivot)?;
                    let cross_product = multiply_polynomials(
                        &below_pivot,
                        &values[pivot_index * rhs.columns + column],
                    )?;
                    let numerator = subtract_polynomials(&diagonal_product, &cross_product)?;
                    values[row * rhs.columns + column] =
                        exact_quotient(&numerator, &previous_pivot)?;
                }
                coefficients[row * size + pivot_index] = Polynomial::zero();
            }
            previous_pivot = pivot;
        }

        let mut solution = Self::zeros(size, rhs.columns)?;
        for right_hand_side in 0..rhs.columns {
            let mut column_values = vec![RationalFunction::zero(); size];
            for row in (0..size).rev() {
                let mut numerator = RationalFunction::from_polynomial(
                    values[row * rhs.columns + right_hand_side].clone(),
                );
                for column in row + 1..size {
                    let coefficient = RationalFunction::from_polynomial(
                        coefficients[row * size + column].clone(),
                    );
                    let product = coefficient.mul(&column_values[column])?;
                    numerator = numerator.sub(&product)?;
                }
                let diagonal =
                    RationalFunction::from_polynomial(coefficients[row * size + row].clone());
                column_values[row] = numerator.div(&diagonal)?;
            }
            for row in 0..size {
                solution.entries[row * rhs.columns + right_hand_side] = column_values[row].clone();
            }
        }
        Ok(solution)
    }

    fn solve_field(&self, rhs: &Self) -> Result<Self, RationalFunctionMatrixError> {
        let size = self.rows;
        if size == 0 {
            return Self::zeros(0, rhs.columns);
        }

        let mut coefficients = self.entries.clone();
        let mut values = rhs.entries.clone();
        for pivot_index in 0..size {
            let Some(pivot_row) =
                (pivot_index..size).find(|&row| !coefficients[row * size + pivot_index].is_zero())
            else {
                return Err(RationalFunctionMatrixError::Singular);
            };
            if pivot_row != pivot_index {
                for column in 0..size {
                    coefficients.swap(pivot_index * size + column, pivot_row * size + column);
                }
                for column in 0..rhs.columns {
                    values.swap(
                        pivot_index * rhs.columns + column,
                        pivot_row * rhs.columns + column,
                    );
                }
            }

            let pivot = coefficients[pivot_index * size + pivot_index].clone();
            for column in pivot_index + 1..size {
                let index = pivot_index * size + column;
                coefficients[index] = coefficients[index].div(&pivot)?;
            }
            for column in 0..rhs.columns {
                let index = pivot_index * rhs.columns + column;
                values[index] = values[index].div(&pivot)?;
            }
            coefficients[pivot_index * size + pivot_index] = RationalFunction::one();

            for row in 0..size {
                if row == pivot_index {
                    continue;
                }
                let factor = coefficients[row * size + pivot_index].clone();
                if factor.is_zero() {
                    continue;
                }
                for column in pivot_index + 1..size {
                    let product = factor.mul(&coefficients[pivot_index * size + column])?;
                    let index = row * size + column;
                    coefficients[index] = coefficients[index].sub(&product)?;
                }
                coefficients[row * size + pivot_index] = RationalFunction::zero();
                for column in 0..rhs.columns {
                    let product = factor.mul(&values[pivot_index * rhs.columns + column])?;
                    let index = row * rhs.columns + column;
                    values[index] = values[index].sub(&product)?;
                }
            }
        }
        Self::new(size, rhs.columns, values)
    }

    fn reduced_row_echelon_form(
        &self,
    ) -> Result<(Vec<Vec<RationalFunction>>, Vec<usize>), RationalFunctionMatrixError> {
        let mut rows: Vec<_> = self.iter_rows().map(<[_]>::to_vec).collect();

        let mut pivot_columns = Vec::new();
        let mut pivot_row = 0;
        for column in 0..self.columns {
            if pivot_row == self.rows {
                break;
            }
            let Some(nonzero_row) =
                (pivot_row..self.rows).find(|&row| !rows[row][column].is_zero())
            else {
                continue;
            };
            rows.swap(pivot_row, nonzero_row);

            let pivot = rows[pivot_row][column].clone();
            for entry in &mut rows[pivot_row] {
                *entry = entry.div(&pivot)?;
            }
            rows[pivot_row][column] = RationalFunction::one();

            for row in 0..self.rows {
                if row == pivot_row {
                    continue;
                }
                let factor = rows[row][column].clone();
                if factor.is_zero() {
                    continue;
                }
                for entry_column in 0..self.columns {
                    let product = factor.mul(&rows[pivot_row][entry_column])?;
                    rows[row][entry_column] = rows[row][entry_column].sub(&product)?;
                }
                rows[row][column] = RationalFunction::zero();
            }

            pivot_columns.push(column);
            pivot_row += 1;
        }
        Ok((rows, pivot_columns))
    }
}

impl Index<(usize, usize)> for RationalFunctionMatrix {
    type Output = RationalFunction;

    fn index(&self, (row, column): (usize, usize)) -> &Self::Output {
        assert!(
            row < self.rows && column < self.columns,
            "matrix index ({row}, {column}) out of bounds for shape ({}, {})",
            self.rows,
            self.columns
        );
        &self.entries[row * self.columns + column]
    }
}

fn rational_matrix_term_count(entries: &[RationalFunction]) -> usize {
    entries
        .iter()
        .map(|entry| entry.numerator().term_count() + entry.denominator().term_count())
        .sum()
}

#[cfg(test)]
mod tests {
    use num_rational::BigRational;

    use super::*;
    use crate::Symbol;

    fn scalar(value: i64) -> RationalFunction {
        RationalFunction::from_rational(BigRational::from_integer(value.into()))
    }

    fn variable(name: &str) -> RationalFunction {
        RationalFunction::variable(Symbol::new(name))
    }

    fn matrix(rows: Vec<Vec<RationalFunction>>) -> RationalFunctionMatrix {
        RationalFunctionMatrix::from_rows(rows).expect("rectangular test matrix")
    }

    #[test]
    fn rectangular_arithmetic_and_transpose_preserve_shapes() {
        let left = matrix(vec![
            vec![scalar(1), scalar(2), scalar(3)],
            vec![scalar(4), scalar(5), scalar(6)],
        ]);
        let right = matrix(vec![
            vec![scalar(7), scalar(8)],
            vec![scalar(9), scalar(10)],
            vec![scalar(11), scalar(12)],
        ]);
        let product = matrix(vec![
            vec![scalar(58), scalar(64)],
            vec![scalar(139), scalar(154)],
        ]);
        assert_eq!(left.mul(&right).expect("compatible product"), product);
        assert_eq!(
            left.sub(&left).expect("equal-shape difference"),
            RationalFunctionMatrix::zeros(2, 3).expect("zero matrix")
        );
        assert_eq!(
            left.transpose().expect("transpose"),
            matrix(vec![
                vec![scalar(1), scalar(4)],
                vec![scalar(2), scalar(5)],
                vec![scalar(3), scalar(6)],
            ])
        );
        assert_eq!(left.get(1, 2), Some(&scalar(6)));
        assert_eq!(left.get(2, 0), None);
        assert!(matches!(
            left.add(&right),
            Err(RationalFunctionMatrixError::ShapeMismatch { .. })
        ));
    }

    #[test]
    fn empty_matrix_shapes_are_explicit_and_safe() {
        let zero_by_three = RationalFunctionMatrix::zeros(0, 3).expect("empty shape");
        assert_eq!(
            zero_by_three.transpose().expect("transpose").shape(),
            (3, 0)
        );
        let three_by_zero = RationalFunctionMatrix::zeros(3, 0).expect("empty shape");
        assert_eq!(
            zero_by_three
                .mul(&RationalFunctionMatrix::zeros(3, 2).expect("right factor"))
                .expect("empty product")
                .shape(),
            (0, 2)
        );
        assert_eq!(
            three_by_zero
                .mul(&RationalFunctionMatrix::zeros(0, 2).expect("right factor"))
                .expect("zero inner dimension")
                .entries(),
            vec![RationalFunction::zero(); 6]
        );
        assert_eq!(
            RationalFunctionMatrix::zeros(0, 0)
                .expect("empty square")
                .determinant()
                .expect("empty determinant"),
            RationalFunction::one()
        );
    }

    #[test]
    fn construction_errors_and_field_rank_are_explicit() {
        assert_eq!(
            RationalFunctionMatrix::new(1, 2, vec![scalar(1)]),
            Err(RationalFunctionMatrixError::EntryCountMismatch {
                rows: 1,
                columns: 2,
                expected: 2,
                actual: 1,
            })
        );
        assert_eq!(
            RationalFunctionMatrix::from_rows(vec![vec![scalar(1), scalar(2)], vec![scalar(3)],]),
            Err(RationalFunctionMatrixError::RaggedRows {
                row: 1,
                expected: 2,
                actual: 1,
            })
        );
        assert_eq!(
            RationalFunctionMatrix::new(usize::MAX, 2, Vec::new()),
            Err(RationalFunctionMatrixError::DimensionOverflow {
                rows: usize::MAX,
                columns: 2,
            })
        );

        let x = variable("x");
        let symbolic = matrix(vec![
            vec![x, RationalFunction::zero()],
            vec![RationalFunction::zero(), RationalFunction::zero()],
        ]);
        assert_eq!(symbolic.rank().expect("rank over Q(x)"), 1);
        assert_eq!(
            RationalFunctionMatrix::zeros(0, 3)
                .expect("empty equations")
                .nullspace_basis()
                .expect("every vector is null"),
            RationalFunctionMatrix::identity(3).expect("identity basis")
        );
    }

    #[test]
    fn determinant_algorithms_cover_polynomial_and_field_entries() {
        let x = variable("x");
        let x_squared = x.mul(&x).expect("polynomial product");
        let x_cubed = x_squared.mul(&x).expect("polynomial product");
        let expected = x_cubed
            .sub(&x.mul(&scalar(6)).expect("polynomial product"))
            .expect("polynomial difference")
            .add(&scalar(4))
            .expect("polynomial sum");
        let polynomial_matrix = matrix(vec![
            vec![x.clone(), scalar(1), scalar(2)],
            vec![scalar(1), x.clone(), scalar(1)],
            vec![scalar(2), scalar(1), x.clone()],
        ]);
        assert_eq!(
            polynomial_matrix
                .determinant_bareiss()
                .expect("Bareiss determinant"),
            expected
        );
        assert_eq!(
            polynomial_matrix
                .determinant_field()
                .expect("field determinant"),
            expected
        );
        assert_eq!(
            polynomial_matrix
                .determinant()
                .expect("dispatched determinant"),
            expected
        );

        let pivoting_matrix = matrix(vec![
            vec![RationalFunction::zero(), x.clone()],
            vec![scalar(1), scalar(1)],
        ]);
        assert_eq!(
            pivoting_matrix.determinant().expect("row pivoting"),
            x.neg()
        );

        let reciprocal_x = scalar(1).div(&x).expect("nonzero variable");
        let field_matrix = matrix(vec![
            vec![reciprocal_x.clone(), scalar(1)],
            vec![scalar(1), scalar(2)],
        ]);
        let expected_field_det = scalar(2)
            .div(&x)
            .expect("nonzero variable")
            .sub(&scalar(1))
            .expect("field difference");
        assert_eq!(
            field_matrix.determinant().expect("field determinant"),
            expected_field_det
        );
        assert_eq!(
            matrix(vec![vec![scalar(1), scalar(2)], vec![scalar(2), scalar(4)]])
                .determinant()
                .expect("singular determinant"),
            RationalFunction::zero()
        );
    }

    #[test]
    fn exact_solves_inverse_rank_and_nullspace_use_field_semantics() {
        let x = variable("x");
        let coefficients = matrix(vec![vec![x.clone(), scalar(1)], vec![scalar(1), x.clone()]]);
        let identity = RationalFunctionMatrix::identity(2).expect("identity");
        let inverse = coefficients.inverse().expect("nonsingular matrix");
        assert_eq!(
            coefficients.mul(&inverse).expect("matrix product"),
            identity
        );
        assert_eq!(
            coefficients.solve(&identity).expect("multiple RHS"),
            inverse
        );

        let pivoting = matrix(vec![
            vec![RationalFunction::zero(), scalar(1)],
            vec![x.clone(), scalar(1)],
        ]);
        let rhs = matrix(vec![vec![scalar(1)], vec![scalar(2)]]);
        let pivoting_solution = pivoting.solve(&rhs).expect("Bareiss row pivoting");
        assert_eq!(pivoting.mul(&pivoting_solution).expect("verify solve"), rhs);

        let reciprocal_x = scalar(1).div(&x).expect("nonzero variable");
        let field_coefficients = matrix(vec![
            vec![reciprocal_x, scalar(1)],
            vec![scalar(1), scalar(2)],
        ]);
        let field_inverse = field_coefficients
            .inverse()
            .expect("genuine rational-function entries");
        assert_eq!(
            field_coefficients
                .mul(&field_inverse)
                .expect("verify field inverse"),
            identity
        );

        let rectangular = matrix(vec![
            vec![scalar(1), x.clone(), RationalFunction::zero()],
            vec![
                RationalFunction::zero(),
                RationalFunction::zero(),
                scalar(1),
            ],
        ]);
        assert_eq!(rectangular.rank().expect("field rank"), 2);
        let nullspace = rectangular.nullspace_basis().expect("nullspace basis");
        assert_eq!(nullspace.shape(), (3, 1));
        assert_eq!(
            nullspace.entries(),
            &[x.neg(), scalar(1), RationalFunction::zero()]
        );
        assert_eq!(
            rectangular.mul(&nullspace).expect("nullspace residual"),
            RationalFunctionMatrix::zeros(2, 1).expect("zero residual")
        );

        let singular = matrix(vec![vec![scalar(1), scalar(2)], vec![scalar(2), scalar(4)]]);
        assert_eq!(
            singular.solve(&identity),
            Err(RationalFunctionMatrixError::Singular)
        );
        assert!(matches!(
            rectangular.determinant(),
            Err(RationalFunctionMatrixError::NotSquare { .. })
        ));
    }

    #[test]
    fn rational_function_matrix_supports_tuple_index_and_iter_rows() {
        let x = variable("x");
        let m = matrix(vec![vec![scalar(1), x.clone()], vec![scalar(2), scalar(3)]]);
        assert_eq!(m[(0, 0)], scalar(1));
        assert_eq!(m[(0, 1)], x);
        assert_eq!(m[(1, 0)], scalar(2));
        assert_eq!(m[(1, 1)], scalar(3));
        let rows: Vec<&[RationalFunction]> = m.iter_rows().collect();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0], &[scalar(1), x]);
        assert_eq!(rows[1], &[scalar(2), scalar(3)]);
    }
}
