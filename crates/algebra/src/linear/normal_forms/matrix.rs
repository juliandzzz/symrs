use std::alloc::Layout;
use std::ops::{AddAssign, Index, IndexMut, Mul};

use thiserror::Error;

/// A row-major dense matrix with an explicit shape, including empty dimensions.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DenseMatrix<T> {
    rows: usize,
    cols: usize,
    entries: Vec<T>,
}

/// Invalid matrix dimensions or storage length.
#[derive(Clone, Copy, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum MatrixShapeError {
    #[error("matrix shape {rows} × {cols} overflows the address space")]
    SizeOverflow { rows: usize, cols: usize },
    #[error("matrix shape {rows} × {cols} does not match {entries} entries")]
    EntryCount {
        rows: usize,
        cols: usize,
        entries: usize,
    },
    #[error("cannot multiply a matrix with {left_cols} columns by one with {right_rows} rows")]
    ProductDimension { left_cols: usize, right_rows: usize },
}

impl<T> DenseMatrix<T> {
    /// Constructs a matrix from its entries listed consecutively by row.
    pub fn new(rows: usize, cols: usize, entries: Vec<T>) -> Result<Self, MatrixShapeError> {
        if checked_size::<T>(rows, cols)? != entries.len() {
            return Err(MatrixShapeError::EntryCount {
                rows,
                cols,
                entries: entries.len(),
            });
        }
        Ok(Self {
            rows,
            cols,
            entries,
        })
    }

    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    #[must_use]
    pub const fn cols(&self) -> usize {
        self.cols
    }

    #[must_use]
    pub fn as_slice(&self) -> &[T] {
        &self.entries
    }

    #[must_use]
    pub fn transpose(&self) -> Self
    where
        T: Clone,
    {
        let mut entries = Vec::with_capacity(self.entries.len());
        if self.rows != 0 {
            for col in 0..self.cols {
                entries.extend((0..self.rows).map(|row| self[(row, col)].clone()));
            }
        }
        Self {
            rows: self.cols,
            cols: self.rows,
            entries,
        }
    }

    /// Multiplies two matrices. `T::default()` must be the additive identity.
    pub fn multiply(&self, right: &Self) -> Result<Self, MatrixShapeError>
    where
        T: Default + for<'a> AddAssign<&'a T>,
        for<'a, 'b> &'a T: Mul<&'b T, Output = T>,
    {
        if self.cols != right.rows {
            return Err(MatrixShapeError::ProductDimension {
                left_cols: self.cols,
                right_rows: right.rows,
            });
        }
        let mut result = Self::from_fn(self.rows, right.cols, |_, _| T::default())?;
        if right.cols != 0 {
            for row in 0..self.rows {
                for k in 0..self.cols {
                    for col in 0..right.cols {
                        result[(row, col)] += &(&self[(row, k)] * &right[(k, col)]);
                    }
                }
            }
        }
        Ok(result)
    }

    pub fn from_fn(
        rows: usize,
        cols: usize,
        mut entry: impl FnMut(usize, usize) -> T,
    ) -> Result<Self, MatrixShapeError> {
        let size = checked_size::<T>(rows, cols)?;
        let entries = (0..size)
            .map(|index| entry(index / cols, index % cols))
            .collect();
        Ok(Self {
            rows,
            cols,
            entries,
        })
    }

    pub(super) fn swap_rows(&mut self, a: usize, b: usize) {
        for col in 0..self.cols {
            self.entries.swap(a * self.cols + col, b * self.cols + col);
        }
    }

    pub(super) fn swap_cols(&mut self, a: usize, b: usize) {
        for row in 0..self.rows {
            self.entries.swap(row * self.cols + a, row * self.cols + b);
        }
    }

    fn offset(&self, row: usize, col: usize) -> usize {
        assert!(
            row < self.rows && col < self.cols,
            "matrix index out of bounds"
        );
        row * self.cols + col
    }
}

impl<T> Index<(usize, usize)> for DenseMatrix<T> {
    type Output = T;

    fn index(&self, (row, col): (usize, usize)) -> &T {
        &self.entries[self.offset(row, col)]
    }
}

impl<T> IndexMut<(usize, usize)> for DenseMatrix<T> {
    fn index_mut(&mut self, (row, col): (usize, usize)) -> &mut T {
        let offset = self.offset(row, col);
        &mut self.entries[offset]
    }
}

fn checked_size<T>(rows: usize, cols: usize) -> Result<usize, MatrixShapeError> {
    let overflow = MatrixShapeError::SizeOverflow { rows, cols };
    let size = rows.checked_mul(cols).ok_or(overflow)?;
    Layout::array::<T>(size).map_err(|_| overflow)?;
    Ok(size)
}
