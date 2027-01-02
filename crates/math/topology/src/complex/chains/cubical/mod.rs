//! Oriented integral chains of products of subdivided intervals.

use num_bigint::BigInt;
use symrs_algebra::linear::normal_forms::SparseIntegerMatrix;

use super::CellularChains;
use crate::{Result, TopologyError};

impl CellularChains {
    /// Cubical chains of the closed rectangular grid with the given numbers of
    /// unit intervals along its axes. Zero-length axes are points, as is `[]`.
    ///
    /// At each axis, copies over its vertices precede prisms over its edges,
    /// in coordinate order. Products are oriented in the given axis order.
    ///
    /// # Errors
    /// Returns an error on size overflow, allocation failure or cancellation.
    pub fn cubical_grid(lengths: &[usize]) -> Result<Self> {
        // Each axis contributes n + 1 vertices and n edges. Check the entire
        // grid before allocating any of its lower-dimensional slices.
        lengths
            .iter()
            .try_fold(1usize, |cells, n| {
                cells.checked_mul(n.checked_mul(2)?.checked_add(1)?)
            })
            .ok_or(TopologyError::SizeOverflow)?;
        let mut grid = Self::from_sparse(vec![1], vec![])?;
        for &steps in lengths {
            if steps != 0 {
                grid = grid.prism(steps)?;
            }
        }
        Ok(grid)
    }

    fn prism(&self, steps: usize) -> Result<Self> {
        let levels = steps + 1;
        let cells = self.cell_counts();
        // All offsets below are bounded by the checked total grid cell count.
        let counts: Vec<_> = (0..=cells.len())
            .map(|degree| {
                let copies = cells.get(degree).copied().unwrap_or(0) * levels;
                copies
                    + if degree == 0 {
                        0
                    } else {
                        cells[degree - 1] * steps
                    }
            })
            .collect();
        let mut boundaries = Vec::with_capacity(cells.len());
        for degree in 1..counts.len() {
            let stride = cells[degree - 1];
            let copy_rows = levels * stride;
            let copy_cols = levels * cells.get(degree).copied().unwrap_or(0);
            let faces = tiled(self.sparse_boundary(degree), levels, 0, 0);
            let sides = tiled(
                self.sparse_boundary(degree - 1),
                steps,
                copy_rows,
                copy_cols,
            );
            // ∂(c × I) = ∂c × I + (-1)^dim(c) c × (end - start).
            let start = if degree % 2 == 0 { 1 } else { -1 };
            let ends = (0..stride * steps).flat_map(|i| {
                let column = copy_cols + i;
                [
                    (i, column, BigInt::from(start)),
                    (i + stride, column, BigInt::from(-start)),
                ]
            });
            boundaries.push(SparseIntegerMatrix::from_triplets(
                counts[degree - 1],
                counts[degree],
                faces.chain(sides).chain(ends),
            )?);
        }
        Self::from_sparse(counts, boundaries)
    }
}

fn tiled(
    matrix: Option<&SparseIntegerMatrix>,
    copies: usize,
    row_offset: usize,
    col_offset: usize,
) -> impl Iterator<Item = (usize, usize, BigInt)> {
    matrix.into_iter().flat_map(move |matrix| {
        let (height, width) = matrix.shape();
        matrix.triplets().flat_map(move |(row, col, value)| {
            (0..copies).map(move |i| {
                (
                    row_offset + i * height + row,
                    col_offset + i * width + col,
                    value.clone(),
                )
            })
        })
    })
}
