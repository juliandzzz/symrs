//! Validated sparse structure in CSR, or CSC through its transpose.

use thiserror::Error;

/// Maximum number of rows or columns of a sparse pattern.
pub const MAX_DIMENSION: usize = 100_000;
/// Maximum number of stored structural entries.
pub const MAX_NONZEROS: usize = 1_000_000;

/// Invalid or out-of-budget compressed sparse structure.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
pub enum SparsityError {
    #[error("shape {rows} by {cols} exceeds the sparse dimension limit {MAX_DIMENSION}")]
    Dimension { rows: usize, cols: usize },
    #[error("{nonzeros} structural entries exceed the sparse limit {MAX_NONZEROS}")]
    Nonzeros { nonzeros: usize },
    #[error("CSR offsets must start at zero, be nondecreasing, and end at the entry count")]
    InvalidOffsets,
    #[error("column {column} in row {row} is outside the column dimension")]
    ColumnOutOfBounds { row: usize, column: usize },
    #[error("CSR columns in row {row} must be strictly increasing")]
    UnsortedColumns { row: usize },
}

/// A canonical compressed sparse row pattern with sorted, distinct columns.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SparsityPattern {
    cols: usize,
    row_offsets: Vec<usize>,
    column_indices: Vec<usize>,
}

impl SparsityPattern {
    /// Validates and takes ownership of explicit CSR coordinates.
    ///
    /// # Errors
    /// Rejects dimensions or entry counts above the limits, invalid offsets,
    /// out-of-range columns, and duplicate or unsorted columns.
    pub fn from_csr(
        rows: usize,
        cols: usize,
        row_offsets: Vec<usize>,
        column_indices: Vec<usize>,
    ) -> Result<Self, SparsityError> {
        Self::check_dimensions(rows, cols)?;
        Self::check_nonzeros(column_indices.len())?;
        if row_offsets.len() != rows + 1
            || row_offsets[0] != 0
            || row_offsets[rows] != column_indices.len()
            || row_offsets.windows(2).any(|p| p[0] > p[1])
        {
            return Err(SparsityError::InvalidOffsets);
        }
        for (row, p) in row_offsets.windows(2).enumerate() {
            let columns = &column_indices[p[0]..p[1]];
            if let Some(&column) = columns.iter().find(|&&column| column >= cols) {
                return Err(SparsityError::ColumnOutOfBounds { row, column });
            }
            if columns.windows(2).any(|p| p[0] >= p[1]) {
                return Err(SparsityError::UnsortedColumns { row });
            }
        }
        Ok(Self {
            cols,
            row_offsets,
            column_indices,
        })
    }

    pub fn rows(&self) -> usize {
        self.row_offsets.len() - 1
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn row_offsets(&self) -> &[usize] {
        &self.row_offsets
    }

    pub fn column_indices(&self) -> &[usize] {
        &self.column_indices
    }

    /// Returns the transpose in CSR. Its row offsets and column indices are the
    /// original pattern's CSC column offsets and row indices, respectively.
    #[must_use]
    pub fn transpose(&self) -> Self {
        let mut row_offsets = vec![0; self.cols + 1];
        for &column in &self.column_indices {
            row_offsets[column + 1] += 1;
        }
        for i in 0..self.cols {
            row_offsets[i + 1] += row_offsets[i];
        }
        let mut next = row_offsets.clone();
        let mut column_indices = vec![0; self.column_indices.len()];
        for row in 0..self.rows() {
            for &column in self.row(row) {
                column_indices[next[column]] = row;
                next[column] += 1;
            }
        }
        Self {
            cols: self.rows(),
            row_offsets,
            column_indices,
        }
    }

    pub(crate) fn row(&self, row: usize) -> &[usize] {
        &self.column_indices[self.row_offsets[row]..self.row_offsets[row + 1]]
    }

    pub(crate) fn check_dimensions(rows: usize, cols: usize) -> Result<(), SparsityError> {
        if rows > MAX_DIMENSION || cols > MAX_DIMENSION {
            return Err(SparsityError::Dimension { rows, cols });
        }
        Ok(())
    }

    pub(crate) fn check_nonzeros(nonzeros: usize) -> Result<(), SparsityError> {
        if nonzeros > MAX_NONZEROS {
            return Err(SparsityError::Nonzeros { nonzeros });
        }
        Ok(())
    }

    pub(crate) fn from_sorted_rows(
        cols: usize,
        rows: impl IntoIterator<Item = impl IntoIterator<Item = usize>>,
    ) -> Self {
        let mut row_offsets = vec![0];
        let mut column_indices = Vec::new();
        for row in rows {
            column_indices.extend(row);
            row_offsets.push(column_indices.len());
        }
        Self {
            cols,
            row_offsets,
            column_indices,
        }
    }
}
