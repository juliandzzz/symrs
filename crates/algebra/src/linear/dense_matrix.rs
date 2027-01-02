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
    #[error("{pivot_cols} pivot columns exceed matrix width {cols}")]
    PivotColumns { pivot_cols: usize, cols: usize },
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
        check_storage(rows, cols, &entries)?;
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

    pub fn view(&self) -> MatrixView<'_, T> {
        MatrixView {
            rows: self.rows,
            cols: self.cols,
            entries: &self.entries,
        }
    }
    pub fn view_mut(&mut self) -> MatrixViewMut<'_, T> {
        MatrixViewMut {
            rows: self.rows,
            cols: self.cols,
            entries: &mut self.entries,
        }
    }
    /// Returns the row-major storage without copying.
    pub fn into_entries(self) -> Vec<T> {
        self.entries
    }

    pub(in crate::linear) fn swap_rows(&mut self, a: usize, b: usize) {
        self.view_mut().swap_rows(a, b);
    }

    pub(super) fn swap_cols(&mut self, a: usize, b: usize) {
        for row in 0..self.rows {
            self.entries.swap(row * self.cols + a, row * self.cols + b);
        }
    }
}

impl<T> Index<(usize, usize)> for DenseMatrix<T> {
    type Output = T;

    fn index(&self, (row, col): (usize, usize)) -> &T {
        &self.entries[offset(self.rows, self.cols, row, col)]
    }
}

impl<T> IndexMut<(usize, usize)> for DenseMatrix<T> {
    fn index_mut(&mut self, (row, col): (usize, usize)) -> &mut T {
        let offset = offset(self.rows, self.cols, row, col);
        &mut self.entries[offset]
    }
}

/// Contiguous row-major storage borrowed without allocation.
#[derive(Debug, Eq, PartialEq)]
pub struct MatrixView<'a, T> {
    rows: usize,
    cols: usize,
    entries: &'a [T],
}

impl<T> Copy for MatrixView<'_, T> {}
impl<T> Clone for MatrixView<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}

/// Exclusive row-major workspace. Mutations are visible in the original slice.
#[derive(Debug)]
pub struct MatrixViewMut<'a, T> {
    rows: usize,
    cols: usize,
    entries: &'a mut [T],
}

impl<'a, T> MatrixView<'a, T> {
    pub fn new(rows: usize, cols: usize, entries: &'a [T]) -> Result<Self, MatrixShapeError> {
        check_storage(rows, cols, entries)?;
        Ok(Self {
            rows,
            cols,
            entries,
        })
    }
    pub const fn rows(&self) -> usize {
        self.rows
    }
    pub const fn cols(&self) -> usize {
        self.cols
    }
    pub fn as_slice(&self) -> &'a [T] {
        self.entries
    }
}

impl<'a, T> MatrixViewMut<'a, T> {
    pub fn new(rows: usize, cols: usize, entries: &'a mut [T]) -> Result<Self, MatrixShapeError> {
        check_storage(rows, cols, entries)?;
        Ok(Self {
            rows,
            cols,
            entries,
        })
    }
    pub const fn rows(&self) -> usize {
        self.rows
    }
    pub const fn cols(&self) -> usize {
        self.cols
    }
    pub fn as_slice(&self) -> &[T] {
        self.entries
    }
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        self.entries
    }
    pub fn as_view(&self) -> MatrixView<'_, T> {
        MatrixView {
            rows: self.rows,
            cols: self.cols,
            entries: self.entries,
        }
    }
    pub(super) fn swap_rows(&mut self, a: usize, b: usize) {
        for col in 0..self.cols {
            self.entries.swap(a * self.cols + col, b * self.cols + col);
        }
    }
}

impl<T> Index<(usize, usize)> for MatrixView<'_, T> {
    type Output = T;
    fn index(&self, (row, col): (usize, usize)) -> &T {
        &self.entries[offset(self.rows, self.cols, row, col)]
    }
}

impl<T> Index<(usize, usize)> for MatrixViewMut<'_, T> {
    type Output = T;
    fn index(&self, (row, col): (usize, usize)) -> &T {
        &self.entries[offset(self.rows, self.cols, row, col)]
    }
}

impl<T> IndexMut<(usize, usize)> for MatrixViewMut<'_, T> {
    fn index_mut(&mut self, (row, col): (usize, usize)) -> &mut T {
        &mut self.entries[offset(self.rows, self.cols, row, col)]
    }
}

fn offset(rows: usize, cols: usize, row: usize, col: usize) -> usize {
    assert!(row < rows && col < cols, "matrix index out of bounds");
    row * cols + col
}

fn check_storage<T>(rows: usize, cols: usize, entries: &[T]) -> Result<(), MatrixShapeError> {
    if checked_size::<T>(rows, cols)? != entries.len() {
        return Err(MatrixShapeError::EntryCount {
            rows,
            cols,
            entries: entries.len(),
        });
    }
    Ok(())
}

fn checked_size<T>(rows: usize, cols: usize) -> Result<usize, MatrixShapeError> {
    super::dense_entry_count::<T>(rows, cols).ok_or(MatrixShapeError::SizeOverflow { rows, cols })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn views_borrow_the_original_storage_and_check_both_dimensions() {
        let mut a = [1, 2, 3, 4, 5, 6];
        let ptr = a.as_ptr();
        let mut view = MatrixViewMut::new(2, 3, &mut a).unwrap();
        view[(1, 0)] = 7;
        assert_eq!(view.as_view().as_slice().as_ptr(), ptr);
        assert_eq!(a, [1, 2, 3, 7, 5, 6]);
        assert!(matches!(
            MatrixView::new(3, 3, &a),
            Err(MatrixShapeError::EntryCount { .. })
        ));
        assert!(matches!(
            MatrixViewMut::new(usize::MAX, 2, &mut a),
            Err(MatrixShapeError::SizeOverflow { .. })
        ));
        assert_eq!(MatrixView::<f64>::new(0, 7, &[]).unwrap().cols(), 7);
    }
    #[test]
    #[should_panic(expected = "matrix index out of bounds")]
    fn a_column_cannot_alias_the_following_row() {
        let _ = MatrixView::new(2, 2, &[1, 2, 3, 4]).unwrap()[(0, 2)];
    }
}
