//! Canonical sparse integer matrices and transform-free Smith factors.

use num_bigint::BigInt;
use num_traits::Zero;
use symrs_core::{Cancelled, check_cancelled};

use super::{MatrixShapeError, NormalFormError, NormalFormLimits};
use crate::{SparseMatrixZp64, Zp64};

mod exact;
mod front;
mod local;
#[cfg(test)]
mod tests;

type IntegerRow = Vec<(usize, BigInt)>;

/// An integer matrix stored by row, with strictly increasing nonzero columns.
/// Empty dimensions (including unoccupied trailing columns) are preserved.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SparseIntegerMatrix {
    rows: Vec<IntegerRow>,
    columns: usize,
}

impl SparseIntegerMatrix {
    /// Constructs a sparse matrix, summing duplicate entries over the integers.
    pub fn from_triplets(
        rows: usize,
        columns: usize,
        entries: impl IntoIterator<Item = (usize, usize, BigInt)>,
    ) -> Result<Self, NormalFormError> {
        check_cancelled()?;
        let mut data = Vec::new();
        data.try_reserve_exact(rows)
            .map_err(|_| MatrixShapeError::SizeOverflow {
                rows,
                cols: columns,
            })?;
        data.resize_with(rows, Vec::new);
        for (row, column, value) in entries {
            check_cancelled()?;
            if row >= rows || column >= columns {
                return Err(NormalFormError::SparseIndex {
                    row,
                    column,
                    rows,
                    columns,
                });
            }
            if !value.is_zero() {
                data[row].push((column, value));
            }
        }
        for row in &mut data {
            check_cancelled()?;
            if row.windows(2).all(|pair| pair[0].0 < pair[1].0) {
                continue;
            }
            row.sort_unstable_by_key(|entry| entry.0);
            row.dedup_by(|later, first| {
                if later.0 != first.0 {
                    return false;
                }
                first.1 += &later.1;
                true
            });
            row.retain(|entry| !entry.1.is_zero());
        }
        Ok(Self {
            rows: data,
            columns,
        })
    }

    /// Returns `(rows, columns)` including empty rows and columns.
    #[must_use]
    pub fn shape(&self) -> (usize, usize) {
        (self.rows.len(), self.columns)
    }

    /// Nonzeros in row `index`, in increasing column order.
    #[must_use]
    pub fn row(&self, index: usize) -> Option<&[(usize, BigInt)]> {
        self.rows.get(index).map(Vec::as_slice)
    }

    /// Iterates over `(row, column, coefficient)` in row-major order.
    pub fn triplets(&self) -> impl Iterator<Item = (usize, usize, &BigInt)> {
        entries(&self.rows)
    }

    /// Reduces nonzero entries, keeping the shape even at a rank-dropping prime.
    pub fn modular_image(&self, field: Zp64) -> Result<SparseMatrixZp64, Cancelled> {
        image(&self.rows, self.columns, field)
    }

    /// Positive, nonzero invariant factors in divisibility order, including units.
    /// Unlike `integer_smith_form`, does not allocate unimodular transforms.
    pub fn smith_factors(&self) -> Result<Vec<BigInt>, NormalFormError> {
        self.smith_factors_with_limits(NormalFormLimits::unbounded())
    }

    /// As [`Self::smith_factors`], with explicit sparse storage, operation and
    /// coefficient budgets. Matrix entries count stored nonzeros, not empty cells.
    pub fn smith_factors_with_limits(
        &self,
        limits: NormalFormLimits,
    ) -> Result<Vec<BigInt>, NormalFormError> {
        let mut work = Work {
            limits,
            operations: 0,
        };
        check_cancelled()?;
        work.entries(self.rows.iter().map(Vec::len).sum())?;
        for (_, _, v) in self.triplets() {
            check_cancelled()?;
            work.coefficient(v)?;
        }
        exact::factors(&self.rows, &mut work)
    }

    /// Multiplicities of `1, p, ..., p^(e-1), 0` modulo `p^e`, where `p` is
    /// the field characteristic and `e = exponent`. Their sum is the smaller
    /// matrix dimension. For `e = 0` every diagonal entry is zero.
    pub fn smith_multiplicities(
        &self,
        field: Zp64,
        exponent: usize,
    ) -> Result<Vec<usize>, NormalFormError> {
        let mut work = Work {
            limits: NormalFormLimits::unbounded(),
            operations: 0,
        };
        local::all_components(
            &self.rows,
            field,
            exponent,
            self.rows.len().min(self.columns),
            &mut work,
        )
    }
}

fn entries(rows: &[IntegerRow]) -> impl Iterator<Item = (usize, usize, &BigInt)> {
    rows.iter()
        .enumerate()
        .flat_map(|(i, row)| row.iter().map(move |(j, value)| (i, *j, value)))
}

fn image(rows: &[IntegerRow], width: usize, field: Zp64) -> Result<SparseMatrixZp64, Cancelled> {
    let values = entries(rows).map(|(i, j, v)| (i, j, field.reduce_bigint(v)));
    Ok(
        SparseMatrixZp64::try_from_triplets(field, rows.len(), width, values)?
            .expect("canonical integer rows with addressable storage and valid indices"),
    )
}

struct Work {
    limits: NormalFormLimits,
    operations: usize,
}

impl Work {
    fn charge(&mut self) -> Result<(), NormalFormError> {
        self.limits.charge(&mut self.operations)
    }

    fn entries(&self, nnz: usize) -> Result<(), NormalFormError> {
        self.limits.check_shape(1, nnz)
    }

    fn coefficient(&self, value: &BigInt) -> Result<(), NormalFormError> {
        self.limits.check_scalar(0, value.bits())
    }
}
