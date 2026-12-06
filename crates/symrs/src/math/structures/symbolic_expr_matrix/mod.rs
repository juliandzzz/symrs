//! Bounded sparse matrix algebra over the exact Expr scalar domain.
//!
//! Symbolic entry operations use Expr constructors and preserve the union of
//! source domain restrictions at matrix level. Determinants are computed over
//! the exact rational-function field without retaining intermediate pivot guards.

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
    ops::Index,
    sync::LazyLock,
};

use thiserror::Error;

use crate::{DomainCondition, Expr, PolynomialError, RationalFunction, RationalFunctionError};

use arithmetic::ScalarWork;

mod arithmetic;
mod decompositions;
mod determinant;
mod elimination;
mod field;
mod inverse;
mod matrix_functions;
mod number_field;
mod spectral;
mod svd;
#[cfg(test)]
mod tests;

impl SymbolicExprMatrix {
    /// Computes RREF over the rational-function field, not at a specialization.
    pub fn rref(&self) -> Result<RrefResult, SymbolicMatrixError> {
        self.rref_with_limits(SymbolicMatrixLimits::default())
    }

    /// Computes RREF with bounded work and symbolic pivot conditions.
    pub fn rref_with_limits(
        &self,
        limits: SymbolicMatrixLimits,
    ) -> Result<RrefResult, SymbolicMatrixError> {
        let reduced = self.reduce(None, elimination::PivotDomain::Generic, limits)?;
        let matrix = Self::from_field_entries(
            self.rows,
            self.columns,
            reduced
                .rows
                .into_iter()
                .enumerate()
                .flat_map(|(row, entries)| {
                    entries
                        .into_iter()
                        .map(move |(column, value)| (row, column, value))
                }),
            &reduced.conditions,
            limits,
        )?;
        Ok(RrefResult {
            matrix,
            pivots: reduced.pivots,
        })
    }
}

/// Exact reduced row echelon form on the domain of the selected pivots.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RrefResult {
    matrix: SymbolicExprMatrix,
    pivots: Vec<usize>,
}

impl RrefResult {
    /// Returns the reduced matrix.
    pub fn matrix(&self) -> &SymbolicExprMatrix {
        &self.matrix
    }

    /// Consumes the result, returning the reduced matrix.
    pub fn into_matrix(self) -> SymbolicExprMatrix {
        self.matrix
    }

    /// Returns zero-based pivot columns in increasing order.
    pub fn pivot_columns(&self) -> &[usize] {
        &self.pivots
    }

    /// Returns the source domain and sufficient conditions for the selected pivots.
    pub fn domain_conditions(&self) -> &[DomainCondition] {
        self.matrix.domain_conditions()
    }

    /// Returns the rank over the rational-function field.
    pub fn rank(&self) -> usize {
        self.pivots.len()
    }
}

/// Finite limits for sparse Expr matrices and polynomial determinant work.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SymbolicMatrixLimits {
    /// Maximum row count.
    pub max_rows: usize,
    /// Maximum column count.
    pub max_columns: usize,
    /// Maximum explicitly stored matrix entries, including symbolic fill-in.
    pub max_nonzero_entries: usize,
    /// Maximum triplets, or dense cells in from_rows, consumed by a constructor.
    pub max_input_entries: usize,
    /// Maximum exact scalar arithmetic steps in one matrix operation.
    pub max_scalar_operations: usize,
    /// Maximum distinct Expr nodes reachable from any stored scalar entry.
    pub max_expression_nodes: usize,
    /// Maximum distinct matrix-level domain restrictions.
    pub max_domain_conditions: usize,
    /// Maximum bit length of a nonnegative matrix exponent.
    pub max_exponent_bits: u64,
    /// Maximum matrix order for determinant, adjugate, and spectral computations.
    pub max_determinant_dimension: usize,
    /// Maximum terms in stored or computed polynomial numerators and denominators.
    pub max_polynomial_terms: usize,
    /// Maximum polynomial or rational-function arithmetic steps in one matrix operation.
    pub max_polynomial_operations: usize,
}

impl Default for SymbolicMatrixLimits {
    fn default() -> Self {
        Self {
            max_rows: 512,
            max_columns: 512,
            max_nonzero_entries: 100_000,
            max_input_entries: 100_000,
            max_scalar_operations: 1_000_000,
            max_expression_nodes: 100_000,
            max_domain_conditions: 100_000,
            max_exponent_bits: 1_024,
            max_determinant_dimension: 16,
            max_polynomial_terms: 20_000,
            max_polynomial_operations: 1_000_000,
        }
    }
}

/// The configured matrix resource whose limit was reached.
#[derive(Clone, Copy, Debug, Error, Eq, PartialEq)]
pub enum SymbolicMatrixResource {
    /// Matrix row count exceeded its bound.
    #[error("row count")]
    Rows,
    /// Matrix column count exceeded its bound.
    #[error("column count")]
    Columns,
    /// Stored matrix entries exceeded their bound.
    #[error("stored-entry count")]
    MatrixEntries,
    /// Constructor input entries or dense cells exceeded their bound.
    #[error("input-entry count")]
    InputEntries,
    /// Exact scalar arithmetic exceeded its step bound.
    #[error("scalar-operation count")]
    ScalarOperations,
    /// A stored scalar Expr exceeded its node-count bound.
    #[error("expression-node count")]
    ExpressionNodes,
    /// Matrix-level domain restrictions exceeded their bound.
    #[error("domain-condition count")]
    DomainConditions,
    /// Integer matrix exponent exceeded its bit-length bound.
    #[error("matrix-exponent bit length")]
    ExponentBits,
    /// Determinant or characteristic-polynomial dimension exceeded its bound.
    #[error("determinant dimension")]
    DeterminantDimension,
    /// An input or intermediate polynomial exceeded its term bound.
    #[error("polynomial term count")]
    PolynomialTerms,
    /// Polynomial or rational-function arithmetic exceeded its step bound.
    #[error("polynomial-operation count")]
    PolynomialOperations,
}

/// Errors from bounded sparse symbolic matrix operations.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum SymbolicMatrixError {
    /// Dense row dimensions overflowed addressable cell-count arithmetic.
    #[error("matrix dimensions {rows}x{columns} overflow addressable storage")]
    DimensionOverflow { rows: usize, columns: usize },
    /// A triplet index lies outside the declared shape.
    #[error("matrix entry ({row}, {column}) is outside shape {rows}x{columns}")]
    EntryOutOfBounds {
        row: usize,
        column: usize,
        rows: usize,
        columns: usize,
    },
    /// Rows supplied to from_rows have unequal lengths.
    #[error("matrix row {row} has {actual} columns, expected {expected}")]
    RaggedRows {
        row: usize,
        expected: usize,
        actual: usize,
    },
    /// Elementwise addition requires equal shapes.
    #[error(
        "matrix addition requires equal shapes, got {left_rows}x{left_columns} and {right_rows}x{right_columns}"
    )]
    ShapeMismatch {
        left_rows: usize,
        left_columns: usize,
        right_rows: usize,
        right_columns: usize,
    },
    /// Matrix multiplication requires compatible inner dimensions.
    #[error(
        "matrix product dimensions {left_rows}x{left_columns} and {right_rows}x{right_columns} are incompatible"
    )]
    MultiplicationShapeMismatch {
        left_rows: usize,
        left_columns: usize,
        right_rows: usize,
        right_columns: usize,
    },
    /// The requested operation requires a square matrix.
    #[error("operation requires a square matrix, got {rows}x{columns}")]
    NotSquare { rows: usize, columns: usize },
    /// Matrix exponentiation accepts only nonnegative exponents.
    #[error("negative matrix powers are unsupported")]
    NegativeExponent,
    /// The characteristic-polynomial variable already occurs in the matrix or its guards.
    #[error("characteristic variable {0} must not occur in the matrix")]
    CharacteristicVariableConflict(String),
    /// The matrix exponential needs a time variable independent of the matrix.
    #[error("matrix exponential parameter {0} must not occur in the matrix")]
    ExponentialParameterConflict(String),
    /// The matrix has identically zero determinant over the rational-function field.
    #[error("matrix is singular")]
    Singular,
    /// The right-hand side must have the same number of rows as the coefficient matrix.
    #[error("right-hand side has {actual} rows, expected {expected}")]
    RightHandSideRowMismatch { expected: usize, actual: usize },
    /// At least one right-hand side column is outside the column space.
    #[error("matrix system is inconsistent")]
    Inconsistent,
    /// A consistent system has at least one free variable.
    #[error("matrix system is underdetermined")]
    Underdetermined,
    /// Exact thin SVD is currently implemented for rational entries.
    #[error("exact singular-value decomposition requires rational matrix entries")]
    SvdRequiresRationalEntries,
    /// Cholesky decomposition requires a symmetric matrix.
    #[error("Cholesky decomposition requires a symmetric matrix")]
    NotSymmetric,
    /// An exact Cholesky pivot is nonpositive.
    #[error("matrix is not positive definite")]
    NotPositiveDefinite,
    /// Strict positivity of an exact symbolic Cholesky pivot could not be established.
    #[error("cannot establish positivity of Cholesky pivot {index}")]
    CholeskyPositivityUndetermined { index: usize },
    /// Smith normal form over the integers rejects noninteger entries.
    #[error("Smith normal form requires integer entries, got a noninteger at ({row}, {column})")]
    NonIntegerEntry { row: usize, column: usize },
    /// A nondiagonal Jordan computation on symbolic entries needs a split spectrum.
    #[error("Jordan form for symbolic entries requires eigenvalues in the rational-function field")]
    JordanEigenvaluesOutsideField,
    /// A factor has no supported closed-form root extraction.
    #[error("closed-form roots unavailable for a characteristic factor of degree {degree}")]
    EigenvaluesUnavailable { degree: usize },
    /// The exact terminating logarithm needs a unipotent input matrix.
    #[error("matrix logarithm currently requires a unipotent rational-function matrix")]
    MatrixLogNotUnipotent,
    /// A regular exponential divided difference exceeded the scalar special-function domain or limits.
    #[error(transparent)]
    ExponentialDividedDifference(#[from] crate::HypergeometricError),
    /// A configured finite work or storage bound was reached.
    #[error("symbolic matrix computation exceeded the {resource} resource limit ({limit})")]
    ResourceLimit {
        /// The exhausted resource.
        resource: SymbolicMatrixResource,
        /// The configured bound.
        limit: usize,
    },
    /// An entry cannot be represented by the existing exact polynomial arithmetic.
    #[error(transparent)]
    Polynomial(#[from] PolynomialError),
    /// An entry or intermediate value is outside the exact rational-function field.
    #[error(transparent)]
    RationalFunction(#[from] RationalFunctionError),
    /// Exact characteristic-polynomial factorization failed.
    #[error(transparent)]
    Factorization(#[from] crate::multivariate_factorization::MultivariateFactorizationError),
    /// Exact univariate characteristic-polynomial factorization failed.
    #[error(transparent)]
    UnivariateFactorization(#[from] crate::FactorizationError),
    /// Exact factorization of the rational characteristic polynomial exhausted its budget.
    #[error("Jordan characteristic factorization exceeded the {resource} limit ({limit})")]
    JordanFactorizationLimit {
        resource: crate::FactorizationResource,
        limit: u64,
    },
    /// Exact number-field arithmetic or conjugate-root certification failed.
    #[error(transparent)]
    AlgebraicExtension(#[from] symrs_algebra::extension::ExtensionError),
}

/// An exact sparse matrix over the existing symbolic Expr scalar domain.
///
/// Rows store only nonzero scalar values in ordered column maps. The matrix
/// carries the union of source Expr domain restrictions separately, including
/// restrictions from entries that algebraically cancel to zero. Dimensions are
/// explicit for empty matrices.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SymbolicExprMatrix {
    rows: usize,
    columns: usize,
    entries: Vec<BTreeMap<usize, Expr>>,
    stored_entries: usize,
    domain_conditions: Box<[DomainCondition]>,
}

impl SymbolicExprMatrix {
    /// Creates an all-zero sparse matrix with the requested shape.
    pub fn zeros(rows: usize, columns: usize) -> Result<Self, SymbolicMatrixError> {
        Self::zeros_with_limits(rows, columns, SymbolicMatrixLimits::default())
    }

    /// Creates an all-zero sparse matrix subject to caller-selected limits.
    pub fn zeros_with_limits(
        rows: usize,
        columns: usize,
        limits: SymbolicMatrixLimits,
    ) -> Result<Self, SymbolicMatrixError> {
        validate_shape(rows, columns, limits)?;
        Ok(Self {
            rows,
            columns,
            entries: (0..rows).map(|_| BTreeMap::new()).collect(),
            stored_entries: 0,
            domain_conditions: Box::new([]),
        })
    }

    /// Creates an identity matrix of the requested order.
    pub fn identity(size: usize) -> Result<Self, SymbolicMatrixError> {
        Self::identity_with_limits(size, SymbolicMatrixLimits::default())
    }

    /// Creates an identity matrix subject to caller-selected limits.
    pub fn identity_with_limits(
        size: usize,
        limits: SymbolicMatrixLimits,
    ) -> Result<Self, SymbolicMatrixError> {
        validate_shape(size, size, limits)?;
        if size > limits.max_nonzero_entries {
            return Err(resource_limit(
                SymbolicMatrixResource::MatrixEntries,
                limits.max_nonzero_entries,
            ));
        }
        let mut result = Self::zeros_with_limits(size, size, limits)?;
        for index in 0..size {
            result.set_entry(index, index, Expr::integer(1), limits)?;
        }
        Ok(result)
    }

    /// Creates a sparse matrix from coordinate triplets.
    ///
    /// Duplicate coordinates are added exactly. Rational zero values are not
    /// stored; their domain conditions remain part of the resulting matrix.
    pub fn from_triplets(
        rows: usize,
        columns: usize,
        entries: impl IntoIterator<Item = (usize, usize, Expr)>,
    ) -> Result<Self, SymbolicMatrixError> {
        Self::from_triplets_with_limits(rows, columns, entries, SymbolicMatrixLimits::default())
    }

    /// Creates a sparse matrix from triplets under caller-selected limits.
    pub fn from_triplets_with_limits(
        rows: usize,
        columns: usize,
        entries: impl IntoIterator<Item = (usize, usize, Expr)>,
        limits: SymbolicMatrixLimits,
    ) -> Result<Self, SymbolicMatrixError> {
        validate_shape(rows, columns, limits)?;
        let mut matrix = Self::zeros_with_limits(rows, columns, limits)?;
        let mut conditions = BTreeSet::new();
        let mut work = ScalarWork::new(limits);
        for (input_index, (row, column, value)) in entries.into_iter().enumerate() {
            if input_index >= limits.max_input_entries {
                return Err(resource_limit(
                    SymbolicMatrixResource::InputEntries,
                    limits.max_input_entries,
                ));
            }
            check_expression(&value, limits)?;
            extend_conditions(&mut conditions, value.domain_conditions(), limits)?;
            if row >= rows || column >= columns {
                return Err(SymbolicMatrixError::EntryOutOfBounds {
                    row,
                    column,
                    rows,
                    columns,
                });
            }
            if is_algebraic_zero(&value) {
                continue;
            }
            let combined = if let Some(current) = matrix.entries[row].get(&column) {
                work.add(current, &value)?
            } else {
                value
            };
            matrix.set_entry(row, column, combined, limits)?;
        }
        matrix.domain_conditions = conditions
            .into_iter()
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Ok(matrix)
    }

    /// Creates a matrix from rectangular dense rows.
    ///
    /// The dense cell count is bounded by max_input_entries; use triplets for
    /// large sparse shapes. An empty outer vector has shape 0x0.
    pub fn from_rows(rows: Vec<Vec<Expr>>) -> Result<Self, SymbolicMatrixError> {
        Self::from_rows_with_limits(rows, SymbolicMatrixLimits::default())
    }

    /// Creates a matrix from dense rows under caller-selected limits.
    pub fn from_rows_with_limits(
        rows: Vec<Vec<Expr>>,
        limits: SymbolicMatrixLimits,
    ) -> Result<Self, SymbolicMatrixError> {
        let row_count = rows.len();
        let column_count = rows.first().map_or(0, Vec::len);
        validate_shape(row_count, column_count, limits)?;
        let dense_entries =
            row_count
                .checked_mul(column_count)
                .ok_or(SymbolicMatrixError::DimensionOverflow {
                    rows: row_count,
                    columns: column_count,
                })?;
        if dense_entries > limits.max_input_entries {
            return Err(resource_limit(
                SymbolicMatrixResource::InputEntries,
                limits.max_input_entries,
            ));
        }
        for (row, values) in rows.iter().enumerate() {
            if values.len() != column_count {
                return Err(SymbolicMatrixError::RaggedRows {
                    row,
                    expected: column_count,
                    actual: values.len(),
                });
            }
        }
        let triplets = rows.into_iter().enumerate().flat_map(|(row, values)| {
            values
                .into_iter()
                .enumerate()
                .map(move |(column, value)| (row, column, value))
        });
        Self::from_triplets_with_limits(row_count, column_count, triplets, limits)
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

    /// Returns the number of stored algebraically nonzero entries.
    pub fn stored_entries(&self) -> usize {
        self.stored_entries
    }

    /// Returns the matrix-wide union of source scalar domain restrictions.
    pub fn domain_conditions(&self) -> &[DomainCondition] {
        &self.domain_conditions
    }

    /// Returns an explicitly stored entry, or None for an implicit zero or bad index.
    pub fn get(&self, row: usize, column: usize) -> Option<&Expr> {
        self.entries.get(row)?.get(&column)
    }

    /// Returns a scalar value at an in-range coordinate; implicit entries are exact zero.
    ///
    /// Matrix-wide domain restrictions remain available through domain_conditions.
    pub fn entry(&self, row: usize, column: usize) -> Result<Expr, SymbolicMatrixError> {
        if row >= self.rows || column >= self.columns {
            return Err(SymbolicMatrixError::EntryOutOfBounds {
                row,
                column,
                rows: self.rows,
                columns: self.columns,
            });
        }
        Ok(self.entries[row]
            .get(&column)
            .cloned()
            .unwrap_or_else(|| Expr::integer(0)))
    }

    /// Iterates over stored scalar entries in row-major coordinate order.
    pub fn iter_stored(&self) -> impl Iterator<Item = (usize, usize, &Expr)> + '_ {
        self.entries.iter().enumerate().flat_map(|(row, entries)| {
            entries
                .iter()
                .map(move |(column, value)| (row, *column, value))
        })
    }

    fn ensure_square(&self) -> Result<(), SymbolicMatrixError> {
        if self.rows == self.columns {
            Ok(())
        } else {
            Err(SymbolicMatrixError::NotSquare {
                rows: self.rows,
                columns: self.columns,
            })
        }
    }

    fn ensure_limits(&self, limits: SymbolicMatrixLimits) -> Result<(), SymbolicMatrixError> {
        validate_shape(self.rows, self.columns, limits)?;
        if self.stored_entries > limits.max_nonzero_entries {
            return Err(resource_limit(
                SymbolicMatrixResource::MatrixEntries,
                limits.max_nonzero_entries,
            ));
        }
        if self.domain_conditions.len() > limits.max_domain_conditions {
            return Err(resource_limit(
                SymbolicMatrixResource::DomainConditions,
                limits.max_domain_conditions,
            ));
        }
        for (_, _, value) in self.iter_stored() {
            check_expression(value, limits)?;
        }
        Ok(())
    }

    fn set_entry(
        &mut self,
        row: usize,
        column: usize,
        value: Expr,
        limits: SymbolicMatrixLimits,
    ) -> Result<(), SymbolicMatrixError> {
        check_expression(&value, limits)?;
        let present = self.entries[row].contains_key(&column);
        if is_algebraic_zero(&value) {
            if present {
                self.entries[row].remove(&column);
                self.stored_entries -= 1;
            }
        } else if present {
            self.entries[row].insert(column, value);
        } else {
            let new_count = self.stored_entries.checked_add(1).ok_or_else(|| {
                resource_limit(
                    SymbolicMatrixResource::MatrixEntries,
                    limits.max_nonzero_entries,
                )
            })?;
            if new_count > limits.max_nonzero_entries {
                return Err(resource_limit(
                    SymbolicMatrixResource::MatrixEntries,
                    limits.max_nonzero_entries,
                ));
            }
            self.entries[row].insert(column, value);
            self.stored_entries = new_count;
        }
        Ok(())
    }

    fn from_field_entries<'a>(
        rows: usize,
        columns: usize,
        entries: impl Iterator<Item = (usize, usize, RationalFunction)>,
        source_conditions: impl IntoIterator<Item = &'a DomainCondition>,
        limits: SymbolicMatrixLimits,
    ) -> Result<Self, SymbolicMatrixError> {
        let mut result = Self::zeros_with_limits(rows, columns, limits)?;
        let mut conditions = BTreeSet::new();
        for condition in source_conditions {
            extend_conditions(&mut conditions, std::slice::from_ref(condition), limits)?;
        }
        let mut expressions = field::FieldExprs::default();
        for (row, column, value) in entries {
            let value = expressions.convert(&value)?;
            extend_conditions(&mut conditions, value.domain_conditions(), limits)?;
            result.set_entry(row, column, value, limits)?;
        }
        result.domain_conditions = conditions.into_iter().collect();
        Ok(result)
    }
}

fn validate_shape(
    rows: usize,
    columns: usize,
    limits: SymbolicMatrixLimits,
) -> Result<(), SymbolicMatrixError> {
    if rows > limits.max_rows {
        return Err(resource_limit(
            SymbolicMatrixResource::Rows,
            limits.max_rows,
        ));
    }
    if columns > limits.max_columns {
        return Err(resource_limit(
            SymbolicMatrixResource::Columns,
            limits.max_columns,
        ));
    }
    Ok(())
}

fn resource_limit(resource: SymbolicMatrixResource, limit: usize) -> SymbolicMatrixError {
    SymbolicMatrixError::ResourceLimit { resource, limit }
}

fn is_algebraic_zero(expression: &Expr) -> bool {
    expression
        .as_rational()
        .is_some_and(num_traits::Zero::is_zero)
}

fn check_expression(
    expression: &Expr,
    limits: SymbolicMatrixLimits,
) -> Result<(), SymbolicMatrixError> {
    if expression.node_count() > limits.max_expression_nodes {
        return Err(resource_limit(
            SymbolicMatrixResource::ExpressionNodes,
            limits.max_expression_nodes,
        ));
    }
    Ok(())
}

fn extend_conditions(
    conditions: &mut BTreeSet<DomainCondition>,
    new_conditions: &[DomainCondition],
    limits: SymbolicMatrixLimits,
) -> Result<(), SymbolicMatrixError> {
    for condition in new_conditions {
        if conditions.len() >= limits.max_domain_conditions && !conditions.contains(condition) {
            return Err(resource_limit(
                SymbolicMatrixResource::DomainConditions,
                limits.max_domain_conditions,
            ));
        }
        conditions.insert(condition.clone());
    }
    Ok(())
}

fn union_conditions(
    left: &[DomainCondition],
    right: &[DomainCondition],
    limits: SymbolicMatrixLimits,
) -> Result<Box<[DomainCondition]>, SymbolicMatrixError> {
    let mut conditions = BTreeSet::new();
    extend_conditions(&mut conditions, left, limits)?;
    extend_conditions(&mut conditions, right, limits)?;
    Ok(conditions
        .into_iter()
        .collect::<Vec<_>>()
        .into_boxed_slice())
}

static ZERO_EXPR: LazyLock<Expr> = LazyLock::new(|| Expr::integer(0));

impl Index<(usize, usize)> for SymbolicExprMatrix {
    type Output = Expr;

    fn index(&self, (row, column): (usize, usize)) -> &Self::Output {
        assert!(
            row < self.rows && column < self.columns,
            "matrix index ({row}, {column}) out of bounds for shape ({}, {})",
            self.rows,
            self.columns
        );
        self.entries[row].get(&column).unwrap_or(&ZERO_EXPR)
    }
}

impl fmt::Display for SymbolicExprMatrix {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("[")?;
        for row in 0..self.rows {
            if row > 0 {
                f.write_str(", ")?;
            }
            f.write_str("[")?;
            for column in 0..self.columns {
                if column > 0 {
                    f.write_str(", ")?;
                }
                write!(f, "{}", self[(row, column)])?;
            }
            f.write_str("]")?;
        }
        f.write_str("]")
    }
}
