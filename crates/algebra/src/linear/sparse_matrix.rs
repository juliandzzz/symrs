//! Sparse exact linear algebra over the rational-function field Q(x₁, ..., xₙ).
//!
//! Rows store only nonzero entries. Modular probes can prove full rank;
//! reconstructed solutions require an exact residual check in every row.

use std::{
    alloc::Layout,
    collections::{BTreeMap, BTreeSet},
    ops::Bound::{Excluded, Unbounded},
};

use thiserror::Error;

use super::modular_solve::{
    ModularMatrix, ModularSolveLimits, SparseRationalProbePlan, solve_with_fields,
};
use crate::modular::{PrimePool, large_prime_fields};
use crate::{
    matrix::{RationalFunctionMatrix, RationalFunctionMatrixError},
    rational_function::{RationalFunction, RationalFunctionError},
};

/// Finds an exact solution of `A x = b` over Q or Q(x₁, …, xₙ).
/// Multivariate inputs require full column rank; the constant and univariate
/// paths also handle rank-deficient systems. `None` is not a proof of
/// inconsistency: it also covers unlucky fields, cancellation and exhausted budgets.
pub fn solve_sparse_rational_modular(
    matrix: &SparseRationalFunctionMatrix,
    rhs: &[RationalFunction],
) -> Option<Vec<RationalFunction>> {
    solve_sparse_rational_modular_with_limits(matrix, rhs, ModularSolveLimits::default())
}

/// Finds an exact solution with caller-selected prime and interpolation budgets.
/// Primes that divide coefficient denominators and specializations at poles are
/// skipped. An exact polynomial identity in each row is required before a
/// candidate is returned.
pub fn solve_sparse_rational_modular_with_limits(
    matrix: &SparseRationalFunctionMatrix,
    rhs: &[RationalFunction],
    limits: ModularSolveLimits,
) -> Option<Vec<RationalFunction>> {
    solve_with_fields(
        matrix.modular_input(),
        rhs,
        limits,
        large_prime_fields(limits.max_primes()),
    )
}

/// Finds an exact solution using only the supplied fields, in pool order,
/// subject to the supplied limits. Exhaustion returns `None`, not a proof of
/// inconsistency.
pub fn solve_sparse_rational_modular_with_primes(
    matrix: &SparseRationalFunctionMatrix,
    rhs: &[RationalFunction],
    limits: ModularSolveLimits,
    primes: &PrimePool,
) -> Option<Vec<RationalFunction>> {
    solve_with_fields(
        matrix.modular_input(),
        rhs,
        limits,
        primes.fields().take(limits.max_primes()),
    )
}

impl<'a> SparseRationalProbePlan<'a> {
    /// Rejects incompatible shapes before any field work.
    pub fn new(
        matrix: &'a SparseRationalFunctionMatrix,
        rhs: &'a [RationalFunction],
    ) -> Option<Self> {
        Self::from_input(matrix.modular_input(), rhs)
    }
}

/// Optional limits for sparse matrix construction and elimination.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SparseMatrixLimits {
    /// Maximum number of rows in a sparse matrix.
    pub max_rows: usize,
    /// Maximum number of columns in a sparse matrix.
    pub max_columns: usize,
    /// Maximum number of stored nonzero entries, including fill-in.
    pub max_nonzeros: usize,
    /// Maximum number of input triplets processed by one constructor.
    pub max_input_entries: usize,
    /// Maximum number of exact scalar field operations in one algorithm.
    pub max_field_operations: usize,
    /// Maximum number of cells allocated by dense input/output conversion.
    pub max_dense_entries: usize,
}

impl SparseMatrixLimits {
    /// Removes configurable work limits; representation and storage checks still apply.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_rows: usize::MAX,
            max_columns: usize::MAX,
            max_nonzeros: usize::MAX,
            max_input_entries: usize::MAX,
            max_field_operations: usize::MAX,
            max_dense_entries: usize::MAX,
        }
    }

    #[must_use]
    pub const fn with_max_rows(mut self, limit: usize) -> Self {
        self.max_rows = limit;
        self
    }

    #[must_use]
    pub const fn with_max_columns(mut self, limit: usize) -> Self {
        self.max_columns = limit;
        self
    }

    #[must_use]
    pub const fn with_max_nonzeros(mut self, limit: usize) -> Self {
        self.max_nonzeros = limit;
        self
    }

    #[must_use]
    pub const fn with_max_input_entries(mut self, limit: usize) -> Self {
        self.max_input_entries = limit;
        self
    }

    #[must_use]
    pub const fn with_max_field_operations(mut self, limit: usize) -> Self {
        self.max_field_operations = limit;
        self
    }

    #[must_use]
    pub const fn with_max_dense_entries(mut self, limit: usize) -> Self {
        self.max_dense_entries = limit;
        self
    }
}

impl Default for SparseMatrixLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

/// The sparse matrix resource whose configured limit was reached.
#[derive(Clone, Copy, Debug, Error, Eq, PartialEq)]
pub enum SparseMatrixResource {
    /// The row count exceeded its configured limit.
    #[error("row count")]
    Rows,
    /// The column count exceeded its configured limit.
    #[error("column count")]
    Columns,
    /// The stored nonzero count, including elimination fill-in, exceeded its limit.
    #[error("nonzero-entry count")]
    Nonzeros,
    /// The input triplet count exceeded its configured limit.
    #[error("input-entry count")]
    InputEntries,
    /// Exact scalar arithmetic exceeded its configured operation count.
    #[error("field-operation count")]
    FieldOperations,
    /// A dense input or conversion exceeded its configured cell count.
    #[error("dense-entry count")]
    DenseEntries,
}

/// Errors from sparse exact matrix construction and linear algebra.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum SparseMatrixError {
    /// The caller interrupted the computation or its deadline elapsed.
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    /// A dimension calculation overflowed addressable storage.
    #[error("matrix dimensions {rows}x{columns} overflow addressable storage")]
    DimensionOverflow { rows: usize, columns: usize },
    /// A triplet referred to an index outside the declared matrix shape.
    #[error("matrix entry ({row}, {column}) is outside shape {rows}x{columns}")]
    EntryOutOfBounds {
        row: usize,
        column: usize,
        rows: usize,
        columns: usize,
    },
    /// Rows supplied to from_rows had unequal lengths.
    #[error("matrix row {row} has {actual} columns, expected {expected}")]
    RaggedRows {
        row: usize,
        expected: usize,
        actual: usize,
    },
    /// A requested row index was out of range.
    #[error("row {row} is outside matrix with {rows} rows")]
    RowOutOfBounds { row: usize, rows: usize },
    /// A row operation used the same source and target row.
    #[error("row addition requires distinct source and target rows")]
    SameRow,
    /// Scaling a row by zero would not preserve row equivalence.
    #[error("row scaling requires a nonzero scalar")]
    ZeroRowScale,
    /// The requested operation is defined only for square matrices.
    #[error("operation requires a square matrix, got {rows}x{columns}")]
    NotSquare { rows: usize, columns: usize },
    /// The right-hand side has a different number of rows from the coefficient matrix.
    #[error("right-hand side has {actual_rows} rows, expected {expected_rows}")]
    RightHandSideRowMismatch {
        expected_rows: usize,
        actual_rows: usize,
    },
    /// The square coefficient matrix is singular over the rational-function field.
    #[error("matrix is singular over the rational-function field")]
    Singular,
    /// The computation reached a configured finite resource bound.
    #[error("sparse matrix computation exceeded the {resource} resource limit ({limit})")]
    ResourceLimit {
        /// The exhausted resource.
        resource: SparseMatrixResource,
        /// The configured bound.
        limit: usize,
    },
    /// Exact rational-function field arithmetic failed.
    #[error(transparent)]
    RationalFunction(#[from] RationalFunctionError),
    /// Conversion to the existing dense matrix type failed.
    #[error(transparent)]
    DenseMatrix(#[from] RationalFunctionMatrixError),
}

/// Work counters for a completed sparse row-echelon computation.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SparseEliminationStatistics {
    /// Number of pivot columns found.
    pub pivots: usize,
    /// Exact scalar field operations performed.
    pub field_operations: usize,
    /// Largest stored nonzero count during elimination.
    pub peak_nonzeros: usize,
}

/// An exact matrix over Q(x₁, ..., xₙ) stored as sparse ordered rows.
///
/// The row count and column count are explicit, including for empty matrices.
/// Stored entries are canonical RationalFunction values; zero values are
/// omitted and duplicate construction triplets are summed exactly.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SparseRationalFunctionMatrix {
    rows: usize,
    columns: usize,
    entries: Vec<BTreeMap<usize, RationalFunction>>,
    nonzeros: usize,
}

impl SparseRationalFunctionMatrix {
    pub(super) fn modular_input(&self) -> ModularMatrix<'_> {
        ModularMatrix {
            rows: self.rows,
            columns: self.columns,
            entries: self.iter_nonzero().collect(),
        }
    }

    /// Conservative exact polynomial work for one `A X = B` residual check.
    /// Per nonzero: two products, one sum and up to four cross-multiplication
    /// and subtraction steps when merging different denominators.
    pub fn modular_verification_cost(&self, rhs_columns: usize) -> usize {
        self.nonzeros.saturating_mul(rhs_columns).saturating_mul(7)
    }

    /// Attempts a certified, unique multivariate solution. Failure to find a
    /// good image or to certify every column returns `None`, not a rank verdict.
    pub fn try_modular_solve(&self, rhs: &Self) -> Option<Self> {
        self.try_modular_solve_with_limits(rhs, SparseMatrixLimits::default())
    }

    fn try_modular_solve_with_limits(
        &self,
        rhs: &Self,
        limits: SparseMatrixLimits,
    ) -> Option<Self> {
        let n = self.columns;
        if self.rows.checked_mul(rhs.columns)? > limits.max_dense_entries {
            return None;
        }
        let solution = self.modular_input().solve_columns(&rhs.modular_input())?;
        let entries = solution
            .into_iter()
            .enumerate()
            .filter_map(|(i, value)| (!value.is_zero()).then_some((i % n, i / n, value)));
        Self::from_triplets_with_limits(n, rhs.columns, entries, limits).ok()
    }

    /// Reconstructs and proves a multivariate determinant. `None` includes
    /// nonsquare inputs and exhausted degree, sample or coefficient budgets.
    pub fn try_modular_determinant(&self) -> Option<RationalFunction> {
        self.modular_input().determinant()
    }

    /// Returns independent row and column indices witnessing a nonzero minor.
    /// Its order is a lower bound, not a rank certificate: unlucky images may
    /// lose rank. An exact dependency for every other column proves equality.
    pub fn try_modular_pivot_minor(&self) -> Option<(Vec<usize>, Vec<usize>)> {
        self.modular_input().pivot_minor()
    }

    /// A nonvanishing maximal minor at even one regular specialization
    /// proves full rank over the rational-function field.
    pub fn has_full_rank_modular(&self) -> bool {
        self.modular_input().has_full_rank()
    }

    /// Creates an all-zero sparse matrix with the requested shape.
    pub fn zeros(rows: usize, columns: usize) -> Result<Self, SparseMatrixError> {
        Self::zeros_with_limits(rows, columns, SparseMatrixLimits::default())
    }

    /// Creates an all-zero sparse matrix using caller-selected limits.
    pub fn zeros_with_limits(
        rows: usize,
        columns: usize,
        limits: SparseMatrixLimits,
    ) -> Result<Self, SparseMatrixError> {
        validate_shape(rows, columns, limits)?;
        Ok(Self {
            rows,
            columns,
            entries: (0..rows).map(|_| BTreeMap::new()).collect(),
            nonzeros: 0,
        })
    }

    /// Creates an identity matrix of the requested order.
    pub fn identity(size: usize) -> Result<Self, SparseMatrixError> {
        Self::identity_with_limits(size, SparseMatrixLimits::default())
    }

    /// Creates an identity matrix using caller-selected limits.
    pub fn identity_with_limits(
        size: usize,
        limits: SparseMatrixLimits,
    ) -> Result<Self, SparseMatrixError> {
        validate_shape(size, size, limits)?;
        if size > limits.max_nonzeros {
            return Err(resource_limit(
                SparseMatrixResource::Nonzeros,
                limits.max_nonzeros,
            ));
        }
        let mut entries = (0..size).map(|_| BTreeMap::new()).collect::<Vec<_>>();
        for (index, row) in entries.iter_mut().enumerate() {
            symrs_core::check_cancelled()?;
            row.insert(index, RationalFunction::one());
        }
        Ok(Self {
            rows: size,
            columns: size,
            entries,
            nonzeros: size,
        })
    }

    /// Creates a sparse matrix from coordinate triplets.
    ///
    /// Duplicate coordinates are added; exact cancellations and explicit zeros
    /// are not stored. Triplets are checked as they are consumed.
    pub fn from_triplets(
        rows: usize,
        columns: usize,
        entries: impl IntoIterator<Item = (usize, usize, RationalFunction)>,
    ) -> Result<Self, SparseMatrixError> {
        Self::from_triplets_with_limits(rows, columns, entries, SparseMatrixLimits::default())
    }

    /// Creates a sparse matrix from triplets using caller-selected limits.
    pub fn from_triplets_with_limits(
        rows: usize,
        columns: usize,
        entries: impl IntoIterator<Item = (usize, usize, RationalFunction)>,
        limits: SparseMatrixLimits,
    ) -> Result<Self, SparseMatrixError> {
        validate_shape(rows, columns, limits)?;
        let mut matrix = Self::zeros_with_limits(rows, columns, limits)?;
        let mut budget = WorkBudget::new(limits, 0);
        for (input_index, (row, column, value)) in entries.into_iter().enumerate() {
            symrs_core::check_cancelled()?;
            if input_index >= limits.max_input_entries {
                return Err(resource_limit(
                    SparseMatrixResource::InputEntries,
                    limits.max_input_entries,
                ));
            }
            if row >= rows || column >= columns {
                return Err(SparseMatrixError::EntryOutOfBounds {
                    row,
                    column,
                    rows,
                    columns,
                });
            }
            if value.is_zero() {
                continue;
            }
            let combined = if let Some(current) = matrix.entries[row].get(&column) {
                budget.add(current, &value)?
            } else {
                value
            };
            matrix.set_entry(row, column, combined, &mut budget)?;
        }
        Ok(matrix)
    }

    /// Creates a sparse matrix from rectangular dense rows.
    ///
    /// Dense input is limited by max_dense_entries; use triplets for a large
    /// sparse shape.
    pub fn from_rows(rows: Vec<Vec<RationalFunction>>) -> Result<Self, SparseMatrixError> {
        Self::from_rows_with_limits(rows, SparseMatrixLimits::default())
    }

    /// Creates a sparse matrix from rows using caller-selected limits.
    pub fn from_rows_with_limits(
        rows: Vec<Vec<RationalFunction>>,
        limits: SparseMatrixLimits,
    ) -> Result<Self, SparseMatrixError> {
        let row_count = rows.len();
        let column_count = rows.first().map_or(0, Vec::len);
        validate_shape(row_count, column_count, limits)?;
        let dense_entries =
            row_count
                .checked_mul(column_count)
                .ok_or(SparseMatrixError::DimensionOverflow {
                    rows: row_count,
                    columns: column_count,
                })?;
        if dense_entries > limits.max_dense_entries {
            return Err(resource_limit(
                SparseMatrixResource::DenseEntries,
                limits.max_dense_entries,
            ));
        }
        for (row, values) in rows.iter().enumerate() {
            if values.len() != column_count {
                return Err(SparseMatrixError::RaggedRows {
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
                .filter(|(_, value)| !value.is_zero())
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

    /// Returns the matrix shape as (rows, columns).
    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.columns)
    }

    /// Returns the number of stored nonzero entries.
    pub fn nonzeros(&self) -> usize {
        self.nonzeros
    }

    /// Returns a stored nonzero entry, or None for zero or out-of-range indices.
    pub fn get(&self, row: usize, column: usize) -> Option<&RationalFunction> {
        self.entries.get(row)?.get(&column)
    }

    /// Iterates over nonzero entries in row-major coordinate order.
    pub fn iter_nonzero(&self) -> impl Iterator<Item = (usize, usize, &RationalFunction)> + '_ {
        self.entries.iter().enumerate().flat_map(|(row, entries)| {
            entries
                .iter()
                .map(move |(column, value)| (row, *column, value))
        })
    }

    /// Swaps two rows.
    pub fn swap_rows(&mut self, first: usize, second: usize) -> Result<(), SparseMatrixError> {
        self.ensure_row(first)?;
        self.ensure_row(second)?;
        self.entries.swap(first, second);
        Ok(())
    }

    /// Scales a row by a nonzero exact rational-function scalar.
    pub fn scale_row(
        &mut self,
        row: usize,
        scalar: &RationalFunction,
    ) -> Result<(), SparseMatrixError> {
        self.scale_row_with_limits(row, scalar, SparseMatrixLimits::default())
    }

    /// Scales a row under caller-selected fill and arithmetic limits.
    pub fn scale_row_with_limits(
        &mut self,
        row: usize,
        scalar: &RationalFunction,
        limits: SparseMatrixLimits,
    ) -> Result<(), SparseMatrixError> {
        self.ensure_limits(limits)?;
        self.ensure_row(row)?;
        if scalar.is_zero() {
            return Err(SparseMatrixError::ZeroRowScale);
        }
        if scalar.is_one() {
            return Ok(());
        }
        let mut budget = WorkBudget::new(limits, self.nonzeros);
        let mut scaled = BTreeMap::new();
        for (column, value) in &self.entries[row] {
            let product = budget.mul(scalar, value)?;
            if !product.is_zero() {
                scaled.insert(*column, product);
            }
        }
        self.replace_row(row, scaled, limits, &mut budget)?;
        Ok(())
    }

    /// Adds scalar times source to a distinct target row.
    pub fn add_scaled_row(
        &mut self,
        target: usize,
        source: usize,
        scalar: &RationalFunction,
    ) -> Result<(), SparseMatrixError> {
        self.add_scaled_row_with_limits(target, source, scalar, SparseMatrixLimits::default())
    }

    /// Adds scalar times source to a distinct target row under caller limits.
    pub fn add_scaled_row_with_limits(
        &mut self,
        target: usize,
        source: usize,
        scalar: &RationalFunction,
        limits: SparseMatrixLimits,
    ) -> Result<(), SparseMatrixError> {
        self.ensure_limits(limits)?;
        self.ensure_row(target)?;
        self.ensure_row(source)?;
        if target == source {
            return Err(SparseMatrixError::SameRow);
        }
        if scalar.is_zero() {
            return Ok(());
        }
        let mut budget = WorkBudget::new(limits, self.nonzeros);
        let mut updated = self.entries[target].clone();
        let mut updated_nonzeros = self.nonzeros;
        for (column, source_value) in &self.entries[source] {
            let scaled = budget.mul(scalar, source_value)?;
            let was_present = updated.contains_key(column);
            let value = if let Some(target_value) = updated.get(column) {
                budget.add(target_value, &scaled)?
            } else {
                scaled
            };
            if value.is_zero() {
                if was_present {
                    updated.remove(column);
                    updated_nonzeros -= 1;
                }
            } else {
                if !was_present {
                    updated_nonzeros = updated_nonzeros.checked_add(1).ok_or_else(|| {
                        resource_limit(SparseMatrixResource::Nonzeros, limits.max_nonzeros)
                    })?;
                    if updated_nonzeros > limits.max_nonzeros {
                        return Err(resource_limit(
                            SparseMatrixResource::Nonzeros,
                            limits.max_nonzeros,
                        ));
                    }
                }
                updated.insert(*column, value);
            }
        }
        self.replace_row(target, updated, limits, &mut budget)?;
        Ok(())
    }

    /// Converts this matrix to the existing dense rational-function matrix API.
    pub fn to_dense(&self) -> Result<RationalFunctionMatrix, SparseMatrixError> {
        self.to_dense_with_limits(SparseMatrixLimits::default())
    }

    /// Converts to dense storage subject to a caller-selected cell limit.
    pub fn to_dense_with_limits(
        &self,
        limits: SparseMatrixLimits,
    ) -> Result<RationalFunctionMatrix, SparseMatrixError> {
        self.ensure_limits(limits)?;
        let dense_entries =
            RationalFunctionMatrix::entry_count(self.rows, self.columns).map_err(|_| {
                SparseMatrixError::DimensionOverflow {
                    rows: self.rows,
                    columns: self.columns,
                }
            })?;
        if dense_entries > limits.max_dense_entries {
            return Err(resource_limit(
                SparseMatrixResource::DenseEntries,
                limits.max_dense_entries,
            ));
        }
        let mut values = vec![RationalFunction::zero(); dense_entries];
        for (row, column, value) in self.iter_nonzero() {
            values[row * self.columns + column] = value.clone();
        }
        Ok(RationalFunctionMatrix::new(
            self.rows,
            self.columns,
            values,
        )?)
    }

    /// Computes a row-echelon form over the rational-function field.
    pub fn echelon_form(
        &self,
    ) -> Result<(Self, Vec<usize>, SparseEliminationStatistics), SparseMatrixError> {
        self.echelon_form_with_limits(SparseMatrixLimits::default())
    }

    /// Computes row-echelon form using caller-selected fill and work limits.
    pub fn echelon_form_with_limits(
        &self,
        limits: SparseMatrixLimits,
    ) -> Result<(Self, Vec<usize>, SparseEliminationStatistics), SparseMatrixError> {
        let (result, pivots, budget) = self.echelon_internal(limits)?;
        let statistics = budget.statistics(pivots.len());
        Ok((result, pivots, statistics))
    }

    /// Computes the exact rank over the generic rational-function field.
    pub fn rank(&self) -> Result<usize, SparseMatrixError> {
        self.rank_with_limits(SparseMatrixLimits::default())
    }

    /// Computes rank under caller-selected fill and arithmetic limits.
    pub fn rank_with_limits(&self, limits: SparseMatrixLimits) -> Result<usize, SparseMatrixError> {
        self.ensure_limits(limits)?;
        if self.nonzeros == 0 {
            return Ok(0);
        }
        if self.rows.min(self.columns) >= 3
            && self.rows.saturating_mul(self.columns) <= limits.max_nonzeros
            && self.nonzeros <= limits.max_field_operations
            && self.has_full_rank_modular()
        {
            return Ok(self.rows.min(self.columns));
        }
        let (_, pivots, _) = self.echelon_internal(limits)?;
        Ok(pivots.len())
    }

    /// Returns a basis for the right nullspace, with basis vectors as columns.
    pub fn nullspace_basis(&self) -> Result<Self, SparseMatrixError> {
        self.nullspace_basis_with_limits(SparseMatrixLimits::default())
    }

    /// Computes a nullspace basis under caller-selected fill and arithmetic limits.
    pub fn nullspace_basis_with_limits(
        &self,
        limits: SparseMatrixLimits,
    ) -> Result<Self, SparseMatrixError> {
        if self.nonzeros == 0 {
            self.ensure_limits(limits)?;
            return Self::identity_with_limits(self.columns, limits);
        }
        let (echelon, pivots, mut budget) = self.echelon_internal(limits)?;
        let nullity = self.columns - pivots.len();
        // Every free column contributes an independent unit entry to the basis.
        if nullity > limits.max_nonzeros {
            return Err(resource_limit(
                SparseMatrixResource::Nonzeros,
                limits.max_nonzeros,
            ));
        }
        let mut basis = Self::zeros_with_limits(self.columns, nullity, limits)?;
        let free_columns = (0..self.columns).filter(|column| pivots.binary_search(column).is_err());
        for (basis_column, free_column) in free_columns.enumerate() {
            symrs_core::check_cancelled()?;
            let mut vector = BTreeMap::from([(free_column, RationalFunction::one())]);
            for (pivot_row, pivot_column) in pivots.iter().copied().enumerate().rev() {
                let mut sum = RationalFunction::zero();
                for (column, coefficient) in
                    echelon.entries[pivot_row].range((Excluded(pivot_column), Unbounded))
                {
                    if let Some(value) = vector.get(column) {
                        let product = budget.mul(coefficient, value)?;
                        sum = budget.add(&sum, &product)?;
                    }
                }
                if sum.is_zero() {
                    continue;
                }
                let negative_sum = budget.sub(&RationalFunction::zero(), &sum)?;
                let pivot = echelon.entries[pivot_row]
                    .get(&pivot_column)
                    .expect("each pivot row contains its pivot");
                let value = budget.div(&negative_sum, pivot)?;
                if !value.is_zero() {
                    vector.insert(pivot_column, value);
                }
            }
            for (row, value) in vector {
                basis.set_entry(row, basis_column, value, &mut budget)?;
            }
        }
        Ok(basis)
    }

    /// Solves self times X = rhs when self is square and nonsingular.
    ///
    /// Multiple right-hand-side columns are supported. Singular, underdetermined,
    /// and rectangular systems are not returned as partial or parametric solutions.
    pub fn solve(&self, rhs: &Self) -> Result<Self, SparseMatrixError> {
        self.solve_with_limits(rhs, SparseMatrixLimits::default())
    }

    /// Solves a nonsingular square system subject to caller-selected limits.
    pub fn solve_with_limits(
        &self,
        rhs: &Self,
        limits: SparseMatrixLimits,
    ) -> Result<Self, SparseMatrixError> {
        if self.rows != self.columns {
            return Err(SparseMatrixError::NotSquare {
                rows: self.rows,
                columns: self.columns,
            });
        }
        if rhs.rows != self.rows {
            return Err(SparseMatrixError::RightHandSideRowMismatch {
                expected_rows: self.rows,
                actual_rows: rhs.rows,
            });
        }
        self.ensure_limits(limits)?;
        rhs.ensure_limits(limits)?;
        validate_shape(self.columns, rhs.columns, limits)?;
        if self.rows == 0 {
            return Ok(rhs.clone());
        }
        let augmented_columns =
            self.columns
                .checked_add(rhs.columns)
                .ok_or(SparseMatrixError::DimensionOverflow {
                    rows: self.rows,
                    columns: rhs.columns,
                })?;
        validate_shape(self.rows, augmented_columns, limits)?;
        let input_entries = self.nonzeros.checked_add(rhs.nonzeros).ok_or_else(|| {
            resource_limit(SparseMatrixResource::InputEntries, limits.max_input_entries)
        })?;
        if input_entries > limits.max_input_entries {
            return Err(resource_limit(
                SparseMatrixResource::InputEntries,
                limits.max_input_entries,
            ));
        }
        if self.rows >= 3
            && self.rows.saturating_mul(augmented_columns) <= limits.max_nonzeros
            && self.rows.saturating_mul(rhs.columns) <= limits.max_dense_entries
            && self.modular_verification_cost(rhs.columns) <= limits.max_field_operations
            && let Some(solution) = self.try_modular_solve_with_limits(rhs, limits)
        {
            return Ok(solution);
        }
        symrs_core::check_cancelled()?;
        let mut triplets = Vec::with_capacity(input_entries);
        triplets.extend(
            self.iter_nonzero()
                .map(|(row, column, value)| (row, column, value.clone())),
        );
        triplets.extend(
            rhs.iter_nonzero()
                .map(|(row, column, value)| (row, self.columns + column, value.clone())),
        );
        let mut augmented =
            Self::from_triplets_with_limits(self.rows, augmented_columns, triplets, limits)?;
        let mut pivots = Vec::new();
        let mut budget = WorkBudget::new(limits, augmented.nonzeros);
        augmented.eliminate_forward(&mut pivots, &mut budget)?;
        if pivots.len() < self.columns
            || pivots
                .iter()
                .take(self.columns)
                .copied()
                .ne(0..self.columns)
        {
            return Err(SparseMatrixError::Singular);
        }

        if rhs.nonzeros == 0 {
            return Ok(rhs.clone());
        }
        let mut solution = Self::zeros_with_limits(self.columns, rhs.columns, limits)?;
        let active_columns: BTreeSet<_> = rhs.iter_nonzero().map(|(_, col, _)| col).collect();
        for right_column in active_columns {
            symrs_core::check_cancelled()?;
            let mut values = vec![RationalFunction::zero(); self.columns];
            for pivot_row in (0..self.rows).rev() {
                let pivot_column = pivots[pivot_row];
                let mut numerator = augmented.entries[pivot_row]
                    .get(&(self.columns + right_column))
                    .cloned()
                    .unwrap_or_else(RationalFunction::zero);
                for (column, coefficient) in augmented.entries[pivot_row]
                    .range((Excluded(pivot_column), Excluded(self.columns)))
                {
                    if values[*column].is_zero() {
                        continue;
                    }
                    let product = budget.mul(coefficient, &values[*column])?;
                    numerator = budget.sub(&numerator, &product)?;
                }
                if !numerator.is_zero() {
                    let pivot = augmented.entries[pivot_row]
                        .get(&pivot_column)
                        .expect("each coefficient pivot is present");
                    values[pivot_column] = budget.div(&numerator, pivot)?;
                }
            }
            for (row, value) in values.into_iter().enumerate() {
                if value.is_zero() {
                    continue;
                }
                solution.set_entry(row, right_column, value, &mut budget)?;
            }
        }
        Ok(solution)
    }

    fn ensure_row(&self, row: usize) -> Result<(), SparseMatrixError> {
        if row >= self.rows {
            return Err(SparseMatrixError::RowOutOfBounds {
                row,
                rows: self.rows,
            });
        }
        Ok(())
    }

    fn ensure_limits(&self, limits: SparseMatrixLimits) -> Result<(), SparseMatrixError> {
        validate_shape(self.rows, self.columns, limits)?;
        if self.nonzeros > limits.max_nonzeros {
            return Err(resource_limit(
                SparseMatrixResource::Nonzeros,
                limits.max_nonzeros,
            ));
        }
        Ok(())
    }

    fn replace_row(
        &mut self,
        row: usize,
        updated: BTreeMap<usize, RationalFunction>,
        limits: SparseMatrixLimits,
        budget: &mut WorkBudget,
    ) -> Result<(), SparseMatrixError> {
        let new_count = self
            .nonzeros
            .checked_sub(self.entries[row].len())
            .and_then(|count| count.checked_add(updated.len()))
            .ok_or_else(|| resource_limit(SparseMatrixResource::Nonzeros, limits.max_nonzeros))?;
        if new_count > limits.max_nonzeros {
            return Err(resource_limit(
                SparseMatrixResource::Nonzeros,
                limits.max_nonzeros,
            ));
        }
        self.entries[row] = updated;
        self.nonzeros = new_count;
        budget.record_nonzeros(new_count);
        Ok(())
    }

    fn set_entry(
        &mut self,
        row: usize,
        column: usize,
        value: RationalFunction,
        budget: &mut WorkBudget,
    ) -> Result<(), SparseMatrixError> {
        let present = self.entries[row].contains_key(&column);
        if value.is_zero() {
            if present {
                self.entries[row].remove(&column);
                self.nonzeros -= 1;
            }
        } else if present {
            self.entries[row].insert(column, value);
        } else {
            let new_nonzeros = self.nonzeros.checked_add(1).ok_or_else(|| {
                resource_limit(SparseMatrixResource::Nonzeros, budget.max_nonzeros())
            })?;
            if new_nonzeros > budget.max_nonzeros() {
                return Err(resource_limit(
                    SparseMatrixResource::Nonzeros,
                    budget.max_nonzeros(),
                ));
            }
            self.entries[row].insert(column, value);
            self.nonzeros = new_nonzeros;
        }
        budget.record_nonzeros(self.nonzeros);
        Ok(())
    }

    fn remove_entry(&mut self, row: usize, column: usize, budget: &mut WorkBudget) {
        if self.entries[row].remove(&column).is_some() {
            self.nonzeros -= 1;
            budget.record_nonzeros(self.nonzeros);
        }
    }

    fn echelon_internal(
        &self,
        limits: SparseMatrixLimits,
    ) -> Result<(Self, Vec<usize>, WorkBudget), SparseMatrixError> {
        self.ensure_limits(limits)?;
        let mut result = self.clone();
        let mut pivots = Vec::new();
        let mut budget = WorkBudget::new(limits, self.nonzeros);
        result.eliminate_forward(&mut pivots, &mut budget)?;
        Ok((result, pivots, budget))
    }

    fn eliminate_forward(
        &mut self,
        pivots: &mut Vec<usize>,
        budget: &mut WorkBudget,
    ) -> Result<(), SparseMatrixError> {
        // The least active column occurs only at the start of its participating rows.
        let mut active: BTreeSet<_> = self
            .entries
            .iter()
            .enumerate()
            .filter_map(|(row, entries)| entries.first_key_value().map(|(&col, _)| (col, row)))
            .collect();
        while let Some((column, found_row)) = active.pop_first() {
            symrs_core::check_cancelled()?;
            let pivot_row = pivots.len();
            if found_row != pivot_row {
                if let Some((&lead, _)) = self.entries[pivot_row].first_key_value() {
                    active.remove(&(lead, pivot_row));
                    active.insert((lead, found_row));
                }
                self.entries.swap(pivot_row, found_row);
            }
            let pivot = self.entries[pivot_row]
                .get(&column)
                .expect("selected pivot is stored")
                .clone();
            let pivot_tail = self.entries[pivot_row]
                .range((Excluded(column), Unbounded))
                .map(|(entry_column, value)| (*entry_column, value.clone()))
                .collect::<Vec<_>>();

            while let Some(&(lead, row)) = active.first()
                && lead == column
            {
                active.remove(&(lead, row));
                let below = self.entries[row][&column].clone();
                let factor = budget.div(&below, &pivot)?;
                for (entry_column, pivot_value) in &pivot_tail {
                    let product = budget.mul(&factor, pivot_value)?;
                    let old_value = self.entries[row]
                        .get(entry_column)
                        .cloned()
                        .unwrap_or_else(RationalFunction::zero);
                    let new_value = budget.sub(&old_value, &product)?;
                    self.set_entry(row, *entry_column, new_value, budget)?;
                }
                self.remove_entry(row, column, budget);
                if let Some((&next, _)) = self.entries[row].first_key_value() {
                    active.insert((next, row));
                }
            }
            pivots.push(column);
        }
        Ok(())
    }
}

fn validate_shape(
    rows: usize,
    columns: usize,
    limits: SparseMatrixLimits,
) -> Result<(), SparseMatrixError> {
    symrs_core::check_cancelled()?;
    if rows > limits.max_rows {
        return Err(resource_limit(SparseMatrixResource::Rows, limits.max_rows));
    }
    if columns > limits.max_columns {
        return Err(resource_limit(
            SparseMatrixResource::Columns,
            limits.max_columns,
        ));
    }
    Layout::array::<BTreeMap<usize, RationalFunction>>(rows)
        .map_err(|_| SparseMatrixError::DimensionOverflow { rows, columns })?;
    Ok(())
}

fn resource_limit(resource: SparseMatrixResource, limit: usize) -> SparseMatrixError {
    SparseMatrixError::ResourceLimit { resource, limit }
}

struct WorkBudget {
    limits: SparseMatrixLimits,
    field_operations: usize,
    peak_nonzeros: usize,
}

impl WorkBudget {
    fn new(limits: SparseMatrixLimits, initial_nonzeros: usize) -> Self {
        Self {
            limits,
            field_operations: 0,
            peak_nonzeros: initial_nonzeros,
        }
    }

    fn max_nonzeros(&self) -> usize {
        self.limits.max_nonzeros
    }

    fn charge(&mut self) -> Result<(), SparseMatrixError> {
        symrs_core::check_cancelled()?;
        if self.field_operations >= self.limits.max_field_operations {
            return Err(resource_limit(
                SparseMatrixResource::FieldOperations,
                self.limits.max_field_operations,
            ));
        }
        self.field_operations += 1;
        Ok(())
    }

    fn add(
        &mut self,
        left: &RationalFunction,
        right: &RationalFunction,
    ) -> Result<RationalFunction, SparseMatrixError> {
        self.charge()?;
        Ok(left.add(right)?)
    }

    fn sub(
        &mut self,
        left: &RationalFunction,
        right: &RationalFunction,
    ) -> Result<RationalFunction, SparseMatrixError> {
        self.charge()?;
        Ok(left.sub(right)?)
    }

    fn mul(
        &mut self,
        left: &RationalFunction,
        right: &RationalFunction,
    ) -> Result<RationalFunction, SparseMatrixError> {
        self.charge()?;
        Ok(left.mul(right)?)
    }

    fn div(
        &mut self,
        left: &RationalFunction,
        right: &RationalFunction,
    ) -> Result<RationalFunction, SparseMatrixError> {
        self.charge()?;
        Ok(left.div(right)?)
    }

    fn record_nonzeros(&mut self, current: usize) {
        self.peak_nonzeros = self.peak_nonzeros.max(current);
    }

    fn statistics(&self, pivots: usize) -> SparseEliminationStatistics {
        SparseEliminationStatistics {
            pivots,
            field_operations: self.field_operations,
            peak_nonzeros: self.peak_nonzeros,
        }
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

    fn matrix(rows: Vec<Vec<RationalFunction>>) -> SparseRationalFunctionMatrix {
        SparseRationalFunctionMatrix::from_rows(rows).expect("rectangular sparse test matrix")
    }

    #[test]
    fn wide_sparse_rank_respects_custom_storage_and_cancellation() {
        let cols = (1 << 24) + 1;
        let wide = SparseRationalFunctionMatrix::from_triplets(1, cols, [(0, cols - 1, scalar(3))])
            .unwrap();
        assert_eq!(wide.rank(), Ok(1));
        let custom = SparseMatrixLimits::default().with_max_columns(cols - 1);
        assert!(matches!(
            wide.rank_with_limits(custom),
            Err(SparseMatrixError::ResourceLimit {
                resource: SparseMatrixResource::Columns,
                ..
            })
        ));
        let token = symrs_core::CancellationToken::new();
        token.cancel();
        assert!(matches!(
            symrs_core::with_cancellation(&token, || wide.rank()),
            Err(SparseMatrixError::Cancelled(_))
        ));
    }

    #[test]
    fn multivariate_multi_rhs_certifies_all_columns() {
        let vars = [variable("w"), variable("x"), variable("y"), variable("z")];
        for n in [6, 8] {
            let mut entries = Vec::new();
            for i in 0..n {
                entries.push((i, i, vars[i % 4].add(&scalar(i as i64 + 1)).unwrap()));
                entries.push((i, (i + 1) % n, vars[(i + 2) % 4].clone()));
            }
            let a = SparseRationalFunctionMatrix::from_triplets(n, n, entries).unwrap();
            let rhs = SparseRationalFunctionMatrix::from_triplets(
                n,
                3,
                (0..3).map(|i| (2 * i, i, scalar(i as i64 + 1))),
            )
            .unwrap();
            let start = std::time::Instant::now();
            let x = a.try_modular_solve(&rhs).expect("certified reconstruction");
            eprintln!("{n}x{n} sparse, 3 RHS: {:?}", start.elapsed());
            assert_eq!(a.solve(&rhs), Ok(x.clone()));
            assert_eq!(
                a.to_dense().unwrap().mul(&x.to_dense().unwrap()).unwrap(),
                rhs.to_dense().unwrap()
            );
            assert_eq!(a.rank(), Ok(n));
        }
    }

    #[test]
    fn modular_dispatch_preserves_shape_singularity_and_work_limits() {
        let x = variable("x");
        let y = variable("y");
        let a = SparseRationalFunctionMatrix::from_triplets(
            3,
            3,
            [(0, 0, x.clone()), (1, 1, y.clone()), (2, 2, scalar(1))],
        )
        .unwrap();
        let b = SparseRationalFunctionMatrix::identity(3).unwrap();
        let limits = SparseMatrixLimits {
            max_field_operations: 0,
            ..Default::default()
        };
        assert_eq!(
            a.solve_with_limits(&b, limits),
            Err(resource_limit(SparseMatrixResource::FieldOperations, 0))
        );
        let singular = SparseRationalFunctionMatrix::from_triplets(
            3,
            3,
            [(0, 0, x.clone()), (1, 1, y.clone()), (2, 1, y.clone())],
        )
        .unwrap();
        assert_eq!(singular.try_modular_solve(&singular), None);
        assert_eq!(singular.solve(&b), Err(SparseMatrixError::Singular));
        assert_eq!(
            singular.to_dense().unwrap().inverse(),
            Err(RationalFunctionMatrixError::Singular)
        );
        let tall = SparseRationalFunctionMatrix::from_triplets(
            3,
            2,
            [(0, 0, x), (1, 1, y), (2, 1, scalar(1))],
        )
        .unwrap();
        assert_eq!(tall.try_modular_solve(&b), None);
        assert_eq!(
            tall.try_modular_solve(&tall),
            Some(SparseRationalFunctionMatrix::identity(2).unwrap())
        );
        assert!(matches!(
            tall.solve(&tall),
            Err(SparseMatrixError::NotSquare { .. })
        ));
    }

    #[test]
    fn triplet_construction_and_elementary_row_operations_are_exact() {
        let mut value = SparseRationalFunctionMatrix::from_triplets(
            2,
            3,
            vec![
                (0, 1, scalar(1)),
                (0, 1, scalar(2)),
                (0, 2, scalar(0)),
                (1, 0, scalar(4)),
            ],
        )
        .expect("triplet matrix");
        assert_eq!(value.nonzeros(), 2);
        assert_eq!(value.get(0, 1), Some(&scalar(3)));
        assert_eq!(value.get(0, 2), None);
        assert_eq!(
            value
                .iter_nonzero()
                .map(|(r, c, _)| (r, c))
                .collect::<Vec<_>>(),
            vec![(0, 1), (1, 0)]
        );

        value.swap_rows(0, 1).expect("valid row swap");
        value
            .scale_row(
                0,
                &RationalFunction::from_rational(BigRational::new(1.into(), 2.into())),
            )
            .expect("nonzero rational scaling");
        value
            .add_scaled_row(1, 0, &scalar(-3))
            .expect("row addition");
        let dense = value.to_dense().expect("small dense conversion");
        assert_eq!(
            dense.entries(),
            &[
                scalar(2),
                RationalFunction::zero(),
                scalar(0),
                scalar(-6),
                scalar(3),
                scalar(0),
            ]
        );
        let before = value.clone();
        assert_eq!(
            value.scale_row(0, &RationalFunction::zero()),
            Err(SparseMatrixError::ZeroRowScale)
        );
        assert_eq!(
            value, before,
            "a failed row operation leaves input unchanged"
        );
        assert_eq!(
            value.add_scaled_row(0, 0, &scalar(1)),
            Err(SparseMatrixError::SameRow)
        );
    }

    #[test]
    fn constructors_reject_bad_shapes_indices_and_limits() {
        assert!(matches!(
            SparseRationalFunctionMatrix::from_rows(vec![
                vec![scalar(1), scalar(2)],
                vec![scalar(3)]
            ]),
            Err(SparseMatrixError::RaggedRows { row: 1, .. })
        ));
        assert!(matches!(
            SparseRationalFunctionMatrix::from_triplets(1, 1, [(1, 0, scalar(1))]),
            Err(SparseMatrixError::EntryOutOfBounds { .. })
        ));
        assert!(matches!(
            SparseRationalFunctionMatrix::zeros_with_limits(
                2,
                1,
                SparseMatrixLimits::default().with_max_rows(1),
            ),
            Err(SparseMatrixError::ResourceLimit {
                resource: SparseMatrixResource::Rows,
                ..
            })
        ));
        let limits = SparseMatrixLimits {
            max_input_entries: 1,
            ..SparseMatrixLimits::default()
        };
        assert!(matches!(
            SparseRationalFunctionMatrix::from_triplets_with_limits(
                1,
                2,
                [(0, 0, scalar(1)), (0, 1, scalar(1))],
                limits
            ),
            Err(SparseMatrixError::ResourceLimit {
                resource: SparseMatrixResource::InputEntries,
                limit: 1
            })
        ));
    }

    #[test]
    fn rank_nullspace_and_solve_match_dense_certificates() {
        let x = variable("x");
        let rectangular = matrix(vec![
            vec![scalar(1), x.clone(), RationalFunction::zero()],
            vec![
                RationalFunction::zero(),
                RationalFunction::zero(),
                scalar(1),
            ],
        ]);
        let dense_rectangular = rectangular.to_dense().expect("dense equivalent");
        assert_eq!(rectangular.rank().expect("sparse rank"), 2);
        assert_eq!(
            rectangular.rank().expect("repeat sparse rank"),
            dense_rectangular.rank().expect("dense rank")
        );
        let kernel = rectangular.nullspace_basis().expect("sparse nullspace");
        let dense_kernel = dense_rectangular
            .nullspace_basis()
            .expect("dense nullspace");
        assert_eq!(kernel.to_dense().expect("dense kernel"), dense_kernel);
        let residual = dense_rectangular
            .mul(&kernel.to_dense().expect("dense kernel"))
            .expect("kernel product");
        assert_eq!(
            residual.entries(),
            &[RationalFunction::zero(), RationalFunction::zero()]
        );
        assert_eq!(kernel.shape(), (3, 1));
        assert_eq!(kernel.get(0, 0), Some(&x.neg()));
        assert_eq!(kernel.get(1, 0), Some(&scalar(1)));

        let coefficients = matrix(vec![vec![x.clone(), scalar(1)], vec![scalar(1), x.clone()]]);
        let rhs = SparseRationalFunctionMatrix::identity(2).expect("identity RHS");
        let solution = coefficients.solve(&rhs).expect("nonsingular exact solve");
        let dense_coefficients = coefficients.to_dense().expect("dense coefficients");
        let dense_rhs = rhs.to_dense().expect("dense rhs");
        let dense_solution = solution.to_dense().expect("dense solution");
        assert_eq!(
            dense_coefficients.mul(&dense_solution).expect("Ax product"),
            dense_rhs
        );
        assert_eq!(
            dense_solution,
            dense_coefficients.solve(&dense_rhs).expect("dense solve")
        );

        let pivoted = matrix(vec![
            vec![RationalFunction::zero(), x],
            vec![scalar(1), scalar(1)],
        ]);
        let pivoted_rhs = matrix(vec![vec![scalar(1)], vec![scalar(2)]]);
        let pivoted_solution = pivoted
            .solve(&pivoted_rhs)
            .expect("exact row-pivoted solve");
        let dense_pivoted = pivoted.to_dense().expect("dense pivoted matrix");
        let dense_pivoted_rhs = pivoted_rhs.to_dense().expect("dense pivoted RHS");
        let dense_pivoted_solution = pivoted_solution.to_dense().expect("dense pivoted solution");
        assert_eq!(
            dense_pivoted
                .mul(&dense_pivoted_solution)
                .expect("pivoted Ax product"),
            dense_pivoted_rhs
        );
        assert_eq!(
            dense_pivoted.rank().expect("dense pivoted rank"),
            pivoted.rank().expect("sparse pivoted rank")
        );
    }

    #[test]
    fn zero_singular_and_empty_shapes_have_exact_rank_and_errors() {
        let zero = SparseRationalFunctionMatrix::zeros(3, 4).expect("zero matrix");
        assert_eq!(zero.rank().expect("zero rank"), 0);
        assert_eq!(
            zero.rank().expect("sparse zero rank"),
            zero.to_dense()
                .expect("dense zero")
                .rank()
                .expect("dense zero rank")
        );
        assert_eq!(
            zero.nullspace_basis().expect("zero kernel"),
            SparseRationalFunctionMatrix::identity(4).expect("identity kernel")
        );

        let singular = matrix(vec![vec![scalar(1), scalar(2)], vec![scalar(2), scalar(4)]]);
        assert_eq!(singular.rank().expect("singular rank"), 1);
        assert_eq!(
            singular.rank().expect("sparse singular rank"),
            singular
                .to_dense()
                .expect("dense singular matrix")
                .rank()
                .expect("dense singular rank")
        );
        assert_eq!(
            singular.solve(&SparseRationalFunctionMatrix::identity(2).expect("identity")),
            Err(SparseMatrixError::Singular)
        );

        let no_rows = SparseRationalFunctionMatrix::zeros(0, 3).expect("empty equation matrix");
        assert_eq!(no_rows.rank().expect("empty rank"), 0);
        assert_eq!(
            no_rows.rank().expect("sparse empty rank"),
            no_rows
                .to_dense()
                .expect("dense empty matrix")
                .rank()
                .expect("dense empty rank")
        );
        assert_eq!(
            no_rows.nullspace_basis().expect("free variables"),
            SparseRationalFunctionMatrix::identity(3).expect("free-variable basis")
        );
        let rhs = SparseRationalFunctionMatrix::zeros(0, 2).expect("empty RHS");
        assert_eq!(
            SparseRationalFunctionMatrix::zeros(0, 0)
                .expect("empty coefficient matrix")
                .solve(&rhs)
                .expect("unique empty solution")
                .shape(),
            (0, 2)
        );
    }

    #[test]
    fn extreme_sparse_shapes_check_storage_before_allocating() {
        let limits = SparseMatrixLimits::default()
            .with_max_nonzeros(100_000)
            .with_max_field_operations(0);
        let zeros =
            |rows, cols| SparseRationalFunctionMatrix::zeros_with_limits(rows, cols, limits);
        assert!(matches!(
            zeros(usize::MAX, 0),
            Err(SparseMatrixError::DimensionOverflow { .. })
        ));
        let wide = zeros(0, usize::MAX).unwrap();
        assert_eq!(wide.rank_with_limits(limits), Ok(0));
        assert!(matches!(
            wide.nullspace_basis_with_limits(limits),
            Err(SparseMatrixError::DimensionOverflow { .. })
        ));
        assert_eq!(
            zeros(0, 0).unwrap().solve_with_limits(&wide, limits),
            Ok(wide)
        );
        let row = zeros(1, usize::MAX).unwrap();
        assert!(matches!(
            row.to_dense_with_limits(limits),
            Err(SparseMatrixError::DimensionOverflow { .. })
        ));
        let zero_rhs = zeros(1, usize::MAX - 1).unwrap();
        let identity = SparseRationalFunctionMatrix::identity(1).unwrap();
        assert_eq!(
            identity.solve_with_limits(&zero_rhs, limits),
            Ok(zero_rhs.clone())
        );
        assert_eq!(
            zeros(1, 1).unwrap().solve_with_limits(&zero_rhs, limits),
            Err(SparseMatrixError::Singular)
        );
        let no_equations = zeros(0, limits.max_nonzeros + 1).unwrap();
        assert_eq!(
            no_equations.nullspace_basis_with_limits(limits),
            Err(SparseMatrixError::ResourceLimit {
                resource: SparseMatrixResource::Nonzeros,
                limit: limits.max_nonzeros,
            })
        );
        let zero = zeros(100_000, 100_000).unwrap();
        assert_eq!(zero.rank_with_limits(limits), Ok(0));
        assert!(
            zero.rank_with_limits(SparseMatrixLimits {
                max_rows: 0,
                ..limits
            })
            .is_err()
        );
    }

    #[test]
    fn nullspace_checks_mandatory_free_entries_before_allocating_rows() {
        let limits = SparseMatrixLimits {
            max_rows: usize::MAX,
            max_columns: usize::MAX,
            max_nonzeros: 1,
            ..SparseMatrixLimits::default()
        };
        let columns = usize::try_from(1u64 << 40).unwrap_or(1 << 20);
        let wide = SparseRationalFunctionMatrix::from_triplets_with_limits(
            1,
            columns,
            [(0, 0, scalar(1))],
            limits,
        )
        .unwrap();
        assert_eq!(
            wide.nullspace_basis_with_limits(limits),
            Err(SparseMatrixError::ResourceLimit {
                resource: SparseMatrixResource::Nonzeros,
                limit: 1,
            })
        );
    }

    #[test]
    fn solve_visits_only_stored_rhs_columns() {
        let limits = SparseMatrixLimits {
            max_columns: usize::MAX,
            max_field_operations: 1,
            ..SparseMatrixLimits::default()
        };
        let rhs = SparseRationalFunctionMatrix::from_triplets_with_limits(
            1,
            usize::MAX - 1,
            [(0, usize::MAX - 2, scalar(7))],
            limits,
        )
        .unwrap();
        let identity = SparseRationalFunctionMatrix::identity(1).unwrap();
        assert_eq!(identity.solve_with_limits(&rhs, limits), Ok(rhs));
    }

    #[test]
    fn sparse_pivots_follow_displaced_rows_and_new_leading_entries() {
        let limits = SparseMatrixLimits {
            max_columns: usize::MAX,
            ..SparseMatrixLimits::default()
        };
        let last = usize::MAX - 1;
        let value = SparseRationalFunctionMatrix::from_triplets_with_limits(
            4,
            usize::MAX,
            [
                (0, last, scalar(3)),
                (2, 4, scalar(1)),
                (2, 7, scalar(1)),
                (3, 4, scalar(2)),
            ],
            limits,
        )
        .unwrap();
        let (echelon, pivots, statistics) = value.echelon_form_with_limits(limits).unwrap();
        assert_eq!(pivots, vec![4, 7, last]);
        assert_eq!(statistics.field_operations, 3);
        assert_eq!(echelon.get(1, 7), Some(&scalar(-2)));
        assert_eq!(echelon.get(2, last), Some(&scalar(3)));
    }

    #[test]
    fn fill_and_field_operation_limits_return_errors_not_partial_results() {
        let value = matrix(vec![vec![scalar(2), scalar(1)], vec![scalar(1), scalar(1)]]);
        let limits = SparseMatrixLimits {
            max_field_operations: 0,
            ..SparseMatrixLimits::default()
        };
        assert!(matches!(
            value.rank_with_limits(limits),
            Err(SparseMatrixError::ResourceLimit {
                resource: SparseMatrixResource::FieldOperations,
                limit: 0
            })
        ));
        let limits = SparseMatrixLimits {
            max_nonzeros: 1,
            ..SparseMatrixLimits::default()
        };
        assert!(matches!(
            SparseRationalFunctionMatrix::from_triplets_with_limits(
                1,
                2,
                [(0, 0, scalar(1)), (0, 1, scalar(1))],
                limits
            ),
            Err(SparseMatrixError::ResourceLimit {
                resource: SparseMatrixResource::Nonzeros,
                limit: 1
            })
        ));
    }

    #[test]
    fn tridiagonal_elimination_keeps_linear_sparsity() {
        let size = 128;
        let mut triplets = Vec::with_capacity(size * 3 - 2);
        for row in 0..size {
            triplets.push((row, row, scalar(2)));
            if row + 1 < size {
                triplets.push((row, row + 1, scalar(-1)));
                triplets.push((row + 1, row, scalar(-1)));
            }
        }
        let value = SparseRationalFunctionMatrix::from_triplets(size, size, triplets)
            .expect("sparse tridiagonal");
        let (echelon, pivots, statistics) = value.echelon_form().expect("sparse elimination");
        assert_eq!(pivots.len(), size);
        assert_eq!(statistics.field_operations, 3 * (size - 1));
        assert_eq!(statistics.peak_nonzeros, 3 * size - 2);
        assert_eq!(echelon.nonzeros(), 2 * size - 1);
        assert_eq!(statistics.peak_nonzeros, value.nonzeros());
    }
}
