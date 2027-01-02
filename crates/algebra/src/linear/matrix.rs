//! Exact matrix algebra over the rational-function field Q(x_1, ..., x_n).

use std::ops::Index;

use thiserror::Error;

use super::exact_field::{self, EntryProfile, FieldError};
use super::modular_solve::ModularMatrix;
use super::normal_forms::{DenseMatrix, MatrixShapeError};
use super::{CancelOnly, CanonicalRing, fraction_free};
use crate::{Polynomial, RationalFunction, RationalFunctionError, RationalFunctionField};

/// A compact row-major matrix over Q(x_1, ..., x_n).
///
/// Entries are canonical rational-function field values. Matrix operations
/// are algebraic; source-expression domain holes are not represented here.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RationalFunctionMatrix(DenseMatrix<RationalFunction>);

/// Errors returned by exact rational-function matrix operations.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum RationalFunctionMatrixError {
    /// The caller interrupted the computation or its deadline elapsed.
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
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
    /// The elimination kernel rejected an internal workspace or exact quotient.
    #[error(transparent)]
    Elimination(FieldError<RationalFunctionError>),
}

impl From<FieldError<RationalFunctionError>> for RationalFunctionMatrixError {
    fn from(error: FieldError<RationalFunctionError>) -> Self {
        match error {
            FieldError::Cancelled(e) => Self::Cancelled(e),
            FieldError::Arithmetic(e) => Self::RationalFunction(e),
            FieldError::Shape(MatrixShapeError::SizeOverflow { rows, cols }) => {
                Self::DimensionOverflow {
                    rows,
                    columns: cols,
                }
            }
            other => Self::Elimination(other),
        }
    }
}

impl RationalFunctionMatrix {
    /// Creates a matrix from row-major entries and explicit dimensions.
    pub fn new(
        rows: usize,
        columns: usize,
        entries: Vec<RationalFunction>,
    ) -> Result<Self, RationalFunctionMatrixError> {
        let expected = Self::entry_count(rows, columns)?;
        if entries.len() != expected {
            return Err(RationalFunctionMatrixError::EntryCountMismatch {
                rows,
                columns,
                expected,
                actual: entries.len(),
            });
        }
        Ok(Self(
            DenseMatrix::new(rows, columns, entries).expect("validated shape and entry count"),
        ))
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
        let count = Self::entry_count(rows, columns)?;
        Self::new(rows, columns, vec![RationalFunction::zero(); count])
    }

    /// Creates the identity matrix of the requested order.
    pub fn identity(size: usize) -> Result<Self, RationalFunctionMatrixError> {
        let mut result = Self::zeros(size, size)?;
        for diagonal in 0..size {
            result.0[(diagonal, diagonal)] = RationalFunction::one();
        }
        Ok(result)
    }

    /// Returns the number of rows.
    pub fn rows(&self) -> usize {
        self.0.rows()
    }

    /// Returns the number of columns.
    pub fn columns(&self) -> usize {
        self.0.cols()
    }

    /// Returns the shape as (rows, columns).
    pub fn shape(&self) -> (usize, usize) {
        (self.rows(), self.columns())
    }

    /// Returns the row-major entries.
    pub fn entries(&self) -> &[RationalFunction] {
        self.0.as_slice()
    }

    /// Returns an entry, or None when either index is out of range.
    pub fn get(&self, row: usize, column: usize) -> Option<&RationalFunction> {
        if row >= self.rows() || column >= self.columns() {
            return None;
        }
        self.entries().get(row * self.columns() + column)
    }

    /// Iterates over matrix rows as borrowed slices.
    pub fn iter_rows(
        &self,
    ) -> impl ExactSizeIterator<Item = &[RationalFunction]> + DoubleEndedIterator {
        (0..self.rows()).map(move |row| {
            let start = row * self.columns();
            &self.entries()[start..start + self.columns()]
        })
    }

    /// Adds matrices of equal shape over Q(x_1, ..., x_n).
    pub fn add(&self, other: &Self) -> Result<Self, RationalFunctionMatrixError> {
        if self.shape() != other.shape() {
            return Err(RationalFunctionMatrixError::ShapeMismatch {
                left_rows: self.rows(),
                left_columns: self.columns(),
                right_rows: other.rows(),
                right_columns: other.columns(),
            });
        }
        let entries = self
            .entries()
            .iter()
            .zip(other.entries())
            .map(|(left, right)| left.add(right))
            .collect::<Result<Vec<_>, _>>()?;
        Self::new(self.rows(), self.columns(), entries)
    }

    /// Subtracts matrices of equal shape over Q(x_1, ..., x_n).
    pub fn sub(&self, other: &Self) -> Result<Self, RationalFunctionMatrixError> {
        if self.shape() != other.shape() {
            return Err(RationalFunctionMatrixError::ShapeMismatch {
                left_rows: self.rows(),
                left_columns: self.columns(),
                right_rows: other.rows(),
                right_columns: other.columns(),
            });
        }
        let entries = self
            .entries()
            .iter()
            .zip(other.entries())
            .map(|(left, right)| left.sub(right))
            .collect::<Result<Vec<_>, _>>()?;
        Self::new(self.rows(), self.columns(), entries)
    }

    /// Multiplies compatible rectangular matrices over the rational-function field.
    pub fn mul(&self, other: &Self) -> Result<Self, RationalFunctionMatrixError> {
        if self.columns() != other.rows() {
            return Err(RationalFunctionMatrixError::MultiplicationShapeMismatch {
                left_rows: self.rows(),
                left_columns: self.columns(),
                right_rows: other.rows(),
                right_columns: other.columns(),
            });
        }
        let mut result = Self::zeros(self.rows(), other.columns())?;
        if self.entries().is_empty() || other.entries().is_empty() {
            return Ok(result);
        }
        for (row, left_row) in self.iter_rows().enumerate() {
            symrs_core::check_cancelled()?;
            for (left, right_row) in left_row.iter().zip(other.iter_rows()) {
                if left.is_zero() {
                    continue;
                }
                for (column, right) in right_row.iter().enumerate() {
                    if right.is_zero() {
                        continue;
                    }
                    let product = left.mul(right)?;
                    result.0[(row, column)] = result.0[(row, column)].add(&product)?;
                }
            }
        }
        Ok(result)
    }

    /// Transposes this matrix.
    pub fn transpose(&self) -> Result<Self, RationalFunctionMatrixError> {
        Ok(Self(self.0.transpose()))
    }

    /// Computes the exact determinant over Q(x_1, ..., x_n).
    ///
    /// Multivariate images require an exact certificate. Fallback uses Bareiss
    /// elimination for polynomials and field elimination otherwise. The empty
    /// determinant is one.
    pub fn determinant(&self) -> Result<RationalFunction, RationalFunctionMatrixError> {
        symrs_core::check_cancelled()?;
        self.ensure_square()?;
        if self.rows() == 0 {
            return Ok(RationalFunction::one());
        }
        if self.rows() >= 4
            && let Some(value) = self.modular_input().determinant()
        {
            return Ok(value);
        }
        if self.has_polynomial_entries() {
            self.determinant_bareiss_profile(None)
        } else {
            self.determinant_field_profile(None)
        }
    }

    /// Computes rank over the rational-function field, not at a specialization.
    pub fn rank(&self) -> Result<usize, RationalFunctionMatrixError> {
        symrs_core::check_cancelled()?;
        if self.rows().min(self.columns()) >= 3 && self.modular_input().has_full_rank() {
            return Ok(self.rows().min(self.columns()));
        }
        Ok(exact_field::rank(&self.0)?)
    }

    /// Returns a nullspace basis as a matrix whose columns are basis vectors.
    /// Its column count equals columns() - rank().
    pub fn nullspace_basis(&self) -> Result<Self, RationalFunctionMatrixError> {
        let basis = exact_field::nullspace(&self.0)?;
        Self::new(
            basis.len(),
            self.columns(),
            basis.into_iter().flatten().collect(),
        )?
        .transpose()
    }

    /// Solves self * X = rhs when self is a nonsingular square matrix.
    /// Multiple right-hand-side columns are supported.
    pub fn solve(&self, rhs: &Self) -> Result<Self, RationalFunctionMatrixError> {
        symrs_core::check_cancelled()?;
        self.ensure_square()?;
        if rhs.rows() != self.rows() {
            return Err(RationalFunctionMatrixError::RightHandSideRowMismatch {
                expected_rows: self.rows(),
                actual_rows: rhs.rows(),
            });
        }
        if self.rows() >= 3
            && let Some(x) = self.modular_input().solve_columns(&rhs.modular_input())
        {
            return Self::new(rhs.columns(), self.columns(), x)?.transpose();
        }
        if self.has_polynomial_entries() && rhs.has_polynomial_entries() {
            self.solve_bareiss(rhs)
        } else {
            exact_field::solve(&self.0, &rhs.0)?
                .map(Self)
                .ok_or(RationalFunctionMatrixError::Singular)
        }
    }

    /// Computes the inverse of a nonsingular square matrix over the field.
    pub fn inverse(&self) -> Result<Self, RationalFunctionMatrixError> {
        self.ensure_square()?;
        self.solve(&Self::identity(self.rows())?)
    }

    pub(super) fn entry_count(
        rows: usize,
        columns: usize,
    ) -> Result<usize, RationalFunctionMatrixError> {
        super::dense_entry_count::<RationalFunction>(rows, columns)
            .ok_or(RationalFunctionMatrixError::DimensionOverflow { rows, columns })
    }

    fn modular_input(&self) -> ModularMatrix<'_> {
        let entries = self
            .entries()
            .iter()
            .enumerate()
            .filter(|(_, v)| !v.is_zero())
            .map(|(i, v)| (i / self.columns(), i % self.columns(), v))
            .collect();
        ModularMatrix {
            rows: self.rows(),
            columns: self.columns(),
            entries,
        }
    }

    fn ensure_square(&self) -> Result<(), RationalFunctionMatrixError> {
        if self.rows() == self.columns() {
            Ok(())
        } else {
            Err(RationalFunctionMatrixError::NotSquare {
                rows: self.rows(),
                columns: self.columns(),
            })
        }
    }

    fn has_polynomial_entries(&self) -> bool {
        let one = Polynomial::one();
        self.entries()
            .iter()
            .all(|entry| entry.denominator() == &one)
    }

    fn polynomial_matrix(&self) -> Result<DenseMatrix<Polynomial>, RationalFunctionMatrixError> {
        let entries = self
            .entries()
            .iter()
            .map(RationalFunction::to_polynomial)
            .collect::<Result<_, _>>()?;
        DenseMatrix::new(self.rows(), self.columns(), entries)
            .map_err(|error| FieldError::Shape(error).into())
    }

    fn determinant_bareiss_profile(
        &self,
        growth: Option<&mut Vec<usize>>,
    ) -> Result<RationalFunction, RationalFunctionMatrixError> {
        let profile = growth.map(|counts| EntryProfile {
            counts,
            size: Polynomial::term_count,
        });
        let determinant = fraction_free::determinant_profiled(
            &CanonicalRing,
            &self.polynomial_matrix()?,
            &mut CancelOnly,
            profile,
        )?
        .expect("square matrix checked before determinant dispatch");
        Ok(RationalFunction::from_polynomial(determinant))
    }

    fn determinant_field_profile(
        &self,
        growth: Option<&mut Vec<usize>>,
    ) -> Result<RationalFunction, RationalFunctionMatrixError> {
        let profile = growth.map(|counts| EntryProfile {
            counts,
            size: |entry: &RationalFunction| {
                entry.numerator().term_count() + entry.denominator().term_count()
            },
        });
        Ok(exact_field::determinant_profiled(
            &RationalFunctionField,
            &self.0,
            &mut CancelOnly,
            profile,
        )?
        .expect("square matrix checked before determinant dispatch"))
    }

    fn solve_bareiss(&self, rhs: &Self) -> Result<Self, RationalFunctionMatrixError> {
        let solution = fraction_free::solve(
            &CanonicalRing,
            &self.polynomial_matrix()?,
            &rhs.polynomial_matrix()?,
        )?
        .ok_or(RationalFunctionMatrixError::Singular)?;
        let mut entries = Vec::with_capacity(rhs.entries().len());
        for numerator in solution.numerator.into_entries() {
            symrs_core::check_cancelled()?;
            entries.push(RationalFunction::new(
                numerator,
                solution.denominator.clone(),
            )?);
        }
        Self::new(self.rows(), rhs.columns(), entries)
    }
}

impl Index<(usize, usize)> for RationalFunctionMatrix {
    type Output = RationalFunction;

    fn index(&self, (row, column): (usize, usize)) -> &Self::Output {
        &self.0[(row, column)]
    }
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
    fn multivariate_inverse_scales_and_is_exact() {
        let vars = [variable("x"), variable("y"), variable("z")];
        for n in [5, 6] {
            let a = matrix(
                (0..n)
                    .map(|i| {
                        (0..n)
                            .map(|j| {
                                if i == j {
                                    variable("w").add(&scalar(i as i64 + 1)).unwrap()
                                } else {
                                    vars[(i + j) % 3].clone()
                                }
                            })
                            .collect()
                    })
                    .collect(),
            );
            let start = std::time::Instant::now();
            let inverse = a.inverse().unwrap();
            eprintln!("{n}x{n} dense inverse: {:?}", start.elapsed());
            assert_eq!(
                a.mul(&inverse).unwrap(),
                RationalFunctionMatrix::identity(n).unwrap()
            );
            assert_eq!(a.rank(), Ok(n));
        }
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
    fn empty_axes_do_not_require_storage_until_the_result_is_nonempty() {
        let tall = RationalFunctionMatrix::zeros(usize::MAX, 0).unwrap();
        let wide = tall.transpose().unwrap();
        assert_eq!(wide.shape(), (0, usize::MAX));
        assert_eq!(tall.rank(), Ok(0));
        assert_eq!(wide.rank(), Ok(0));
        assert_eq!(tall.nullspace_basis().unwrap().shape(), (0, 0));
        assert_eq!(
            tall.mul(&RationalFunctionMatrix::zeros(0, 0).unwrap()),
            Ok(tall.clone())
        );
        assert!(matches!(
            wide.nullspace_basis(),
            Err(RationalFunctionMatrixError::DimensionOverflow { .. })
        ));
        let overflow = RationalFunctionMatrixError::DimensionOverflow {
            rows: usize::MAX,
            columns: 1,
        };
        assert_eq!(
            tall.mul(&RationalFunctionMatrix::zeros(0, 1).unwrap()),
            Err(overflow.clone())
        );
        assert_eq!(RationalFunctionMatrix::zeros(usize::MAX, 1), Err(overflow));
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
        let mut polynomial_growth = Vec::new();
        let mut field_growth = Vec::new();
        assert_eq!(
            polynomial_matrix
                .determinant_bareiss_profile(Some(&mut polynomial_growth))
                .expect("Bareiss determinant"),
            expected
        );
        assert_eq!(
            polynomial_matrix
                .determinant_field_profile(Some(&mut field_growth))
                .expect("field determinant"),
            expected
        );
        assert_eq!(polynomial_growth.len(), 3);
        assert_eq!(polynomial_growth[0], 9);
        assert_eq!(field_growth.len(), 4);
        assert_eq!(field_growth[0], 18);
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
