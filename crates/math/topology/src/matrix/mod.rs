//! Shared construction and exact elimination of dense matrices.

pub(crate) mod reduction;

use std::alloc::Layout;

use symrs_algebra::linear::normal_forms::{DenseMatrix, MatrixShapeError};

use crate::Result;

pub(crate) fn matrix<T>(
    rows: usize,
    cols: usize,
    mut entry: impl FnMut(usize, usize) -> T,
) -> Result<DenseMatrix<T>> {
    let count = checked_entry_count::<T>(rows, cols)?;
    let entries = (0..count)
        .map(|index| entry(index / cols, index % cols))
        .collect();
    Ok(DenseMatrix::new(rows, cols, entries)?)
}

pub(crate) fn checked_entry_count<T>(rows: usize, cols: usize) -> Result<usize> {
    rows.checked_mul(cols)
        .filter(|&count| Layout::array::<T>(count).is_ok())
        .ok_or(MatrixShapeError::SizeOverflow { rows, cols }.into())
}
