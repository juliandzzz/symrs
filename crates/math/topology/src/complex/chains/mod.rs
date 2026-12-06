use num_bigint::BigInt;
use num_traits::Zero;
use symrs_algebra::linear::normal_forms::DenseMatrix;

use crate::matrix::matrix;
use crate::{Result, TopologyError};

/// A checked finite chain complex of free abelian groups in nonnegative degrees.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CellularChains {
    cell_counts: Vec<usize>,
    boundaries: Vec<DenseMatrix<BigInt>>,
}

impl CellularChains {
    /// Takes one matrix per positive degree, starting with `d₁`. Columns index
    /// source cells and rows index target cells. Every consecutive product must vanish.
    ///
    /// # Errors
    /// Rejects a missing or extra boundary, wrong matrix dimensions, or a
    /// nonzero product of consecutive boundary maps.
    pub fn new(cell_counts: Vec<usize>, boundaries: Vec<DenseMatrix<BigInt>>) -> Result<Self> {
        if boundaries.len() != cell_counts.len().saturating_sub(1) {
            return Err(TopologyError::IncompatibleDimensions);
        }
        for (i, boundary) in boundaries.iter().enumerate() {
            let expected = (cell_counts[i], cell_counts[i + 1]);
            let actual = (boundary.rows(), boundary.cols());
            if expected != actual {
                return Err(TopologyError::BoundaryShape {
                    degree: i + 1,
                    expected,
                    actual,
                });
            }
        }
        for (i, pair) in boundaries.windows(2).enumerate() {
            if pair.iter().any(|m| m.as_slice().iter().all(Zero::is_zero)) {
                continue;
            }
            let product = pair[0]
                .multiply(&pair[1])
                .map_err(|_| TopologyError::SizeOverflow)?;
            if product.as_slice().iter().any(|entry| !entry.is_zero()) {
                return Err(TopologyError::BoundarySquared { degree: i + 2 });
            }
        }
        Ok(Self {
            cell_counts,
            boundaries,
        })
    }

    /// The number of cells in each degree, beginning at degree zero.
    #[must_use]
    pub fn cell_counts(&self) -> &[usize] {
        &self.cell_counts
    }

    /// The map from the given degree to the previous one; `None` in degree zero
    /// or outside the stored range.
    #[must_use]
    pub fn boundary(&self, degree: usize) -> Option<&DenseMatrix<BigInt>> {
        self.boundaries.get(degree.checked_sub(1)?)
    }
}

pub(super) fn boundary_from_incidence<I: IntoIterator<Item = (usize, bool)>>(
    rows: usize,
    cols: usize,
    mut faces: impl FnMut(usize) -> I,
) -> Result<DenseMatrix<BigInt>> {
    let mut boundary = matrix(rows, cols, |_, _| BigInt::ZERO)?;
    for col in 0..cols {
        for (row, negative) in faces(col) {
            boundary[(row, col)] += if negative { -1 } else { 1 };
        }
    }
    Ok(boundary)
}

pub(super) fn alternating_faces(
    faces: impl Iterator<Item = usize>,
) -> impl Iterator<Item = (usize, bool)> {
    faces.enumerate().map(|(i, face)| (face, i % 2 == 1))
}
