//! Sparse exact linear algebra over the rational-function field Q(x₁, ..., xₙ).
//!
//! Rows store only nonzero entries. Elimination is exact Gaussian elimination
//! in the existing rational-function field; no coefficient specialization or
//! floating-point approximation is performed.

use std::{
    collections::BTreeMap,
    ops::Bound::{Excluded, Unbounded},
};

use thiserror::Error;

use crate::{
    matrix::{RationalFunctionMatrix, RationalFunctionMatrixError},
    rational_function::{RationalFunction, RationalFunctionError},
};

/// Default finite limits for sparse matrix construction and elimination.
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

impl Default for SparseMatrixLimits {
    fn default() -> Self {
        Self {
            max_rows: 100_000,
            max_columns: 100_000,
            max_nonzeros: 1_000_000,
            max_input_entries: 1_000_000,
            max_field_operations: 10_000_000,
            max_dense_entries: 100_000,
        }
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
    /// A dimension calculation overflowed usize.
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
            self.rows
                .checked_mul(self.columns)
                .ok_or(SparseMatrixError::DimensionOverflow {
                    rows: self.rows,
                    columns: self.columns,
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
        self.ensure_limits(limits)?;
        let mut result = self.clone();
        let mut pivots = Vec::new();
        let mut budget = WorkBudget::new(limits, self.nonzeros);
        result.eliminate_forward(&mut pivots, &mut budget)?;
        let statistics = budget.statistics(pivots.len());
        Ok((result, pivots, statistics))
    }

    /// Computes the exact rank over the generic rational-function field.
    pub fn rank(&self) -> Result<usize, SparseMatrixError> {
        self.rank_with_limits(SparseMatrixLimits::default())
    }

    /// Computes rank under caller-selected fill and arithmetic limits.
    pub fn rank_with_limits(&self, limits: SparseMatrixLimits) -> Result<usize, SparseMatrixError> {
        let (_, pivots, _) = self.echelon_form_with_limits(limits)?;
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
        let (echelon, pivots, mut budget) = self.echelon_internal(limits)?;
        let mut is_pivot = vec![false; self.columns];
        for &column in &pivots {
            is_pivot[column] = true;
        }
        let free_columns = (0..self.columns)
            .filter(|&column| !is_pivot[column])
            .collect::<Vec<_>>();
        validate_shape(self.columns, free_columns.len(), limits)?;

        let mut basis = Self::zeros_with_limits(self.columns, free_columns.len(), limits)?;
        for (basis_column, free_column) in free_columns.iter().copied().enumerate() {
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

        let mut solution = Self::zeros_with_limits(self.columns, rhs.columns, limits)?;
        for right_column in 0..rhs.columns {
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
        let mut pivot_row = 0;
        for column in 0..self.columns {
            if pivot_row == self.rows {
                break;
            }
            let Some(found_row) =
                (pivot_row..self.rows).find(|&row| self.entries[row].contains_key(&column))
            else {
                continue;
            };
            self.entries.swap(pivot_row, found_row);
            let pivot = self.entries[pivot_row]
                .get(&column)
                .expect("selected pivot is stored")
                .clone();
            let pivot_tail = self.entries[pivot_row]
                .range((Excluded(column), Unbounded))
                .map(|(entry_column, value)| (*entry_column, value.clone()))
                .collect::<Vec<_>>();

            for row in pivot_row + 1..self.rows {
                let Some(below) = self.entries[row].get(&column).cloned() else {
                    continue;
                };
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
            }
            pivots.push(column);
            pivot_row += 1;
        }
        Ok(())
    }
}

fn validate_shape(
    rows: usize,
    columns: usize,
    limits: SparseMatrixLimits,
) -> Result<(), SparseMatrixError> {
    if rows > limits.max_rows {
        return Err(resource_limit(SparseMatrixResource::Rows, limits.max_rows));
    }
    if columns > limits.max_columns {
        return Err(resource_limit(
            SparseMatrixResource::Columns,
            limits.max_columns,
        ));
    }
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
            SparseRationalFunctionMatrix::zeros(usize::MAX, 1),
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
