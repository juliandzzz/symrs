mod cubical;

use std::collections::BTreeMap;
use std::sync::OnceLock;

use num_bigint::BigInt;
use num_traits::Zero;
use symrs_algebra::linear::normal_forms::{DenseMatrix, SparseIntegerMatrix};
use symrs_core::check_cancelled;

use crate::matrix::checked_entry_count;
use crate::{Result, TopologyError};

/// A checked finite chain complex of free abelian groups in nonnegative degrees.
/// Boundaries are sparse; dense views are materialized only on explicit request.
#[derive(Debug, Eq)]
pub struct CellularChains {
    cell_counts: Vec<usize>,
    boundaries: Vec<SparseIntegerMatrix>,
    dense: Vec<OnceLock<DenseMatrix<BigInt>>>,
}

impl CellularChains {
    /// Takes one matrix per positive degree, starting with `d₁`. Columns index
    /// source cells and rows index target cells. Every consecutive product must vanish.
    ///
    /// # Errors
    /// Rejects a missing or extra boundary, wrong matrix dimensions, or a
    /// nonzero product of consecutive boundary maps.
    pub fn new(cell_counts: Vec<usize>, boundaries: Vec<DenseMatrix<BigInt>>) -> Result<Self> {
        let boundaries = boundaries
            .into_iter()
            .map(|matrix| {
                let (rows, cols) = (matrix.rows(), matrix.cols());
                let entries = matrix
                    .into_entries()
                    .into_iter()
                    .enumerate()
                    .map(|(index, value)| (index / cols, index % cols, value));
                SparseIntegerMatrix::from_triplets(rows, cols, entries)
            })
            .collect::<std::result::Result<_, _>>()?;
        Self::from_sparse(cell_counts, boundaries)
    }

    /// Takes sparse integral boundaries in positive degree order, starting at `d₁`.
    /// Validates `d² = 0` exactly, accumulating only one product row at a time.
    ///
    /// # Errors
    /// Rejects inconsistent dimensions, a nonzero composite, or cancellation.
    pub fn from_sparse(
        cell_counts: Vec<usize>,
        boundaries: Vec<SparseIntegerMatrix>,
    ) -> Result<Self> {
        check_cancelled()?;
        if boundaries.len() != cell_counts.len().saturating_sub(1) {
            return Err(TopologyError::IncompatibleDimensions);
        }
        for (i, boundary) in boundaries.iter().enumerate() {
            let expected = (cell_counts[i], cell_counts[i + 1]);
            let actual = boundary.shape();
            if expected != actual {
                return Err(TopologyError::BoundaryShape {
                    degree: i + 1,
                    expected,
                    actual,
                });
            }
        }
        for (i, pair) in boundaries.windows(2).enumerate() {
            if !composite_vanishes(&pair[0], &pair[1])? {
                return Err(TopologyError::BoundarySquared { degree: i + 2 });
            }
        }
        Ok(Self::validated(cell_counts, boundaries))
    }

    /// The number of cells in each degree, beginning at degree zero.
    #[must_use]
    pub fn cell_counts(&self) -> &[usize] {
        &self.cell_counts
    }

    /// The map from the given degree to the previous one; `None` in degree zero
    /// or outside the stored range. No dense matrix is constructed.
    #[must_use]
    pub fn sparse_boundary(&self, degree: usize) -> Option<&SparseIntegerMatrix> {
        self.boundaries.get(degree.checked_sub(1)?)
    }

    /// Dense view of a boundary, cached on first request. Returns `None` if the
    /// degree is absent or the dense representation cannot be allocated. Use
    /// [`Self::try_boundary`] to distinguish these cases.
    #[must_use]
    pub fn boundary(&self, degree: usize) -> Option<&DenseMatrix<BigInt>> {
        self.try_boundary(degree).ok().flatten()
    }

    /// Dense view with checked storage. Prefer [`Self::sparse_boundary`] for large complexes.
    ///
    /// # Errors
    /// Returns an error if the dense representation exceeds available storage.
    pub fn try_boundary(&self, degree: usize) -> Result<Option<&DenseMatrix<BigInt>>> {
        let Some(sparse) = self.sparse_boundary(degree) else {
            return Ok(None);
        };
        let cache = &self.dense[degree - 1];
        if let Some(matrix) = cache.get() {
            return Ok(Some(matrix));
        }
        let (rows, cols) = sparse.shape();
        let count = checked_entry_count::<BigInt>(rows, cols)?;
        let mut entries = Vec::new();
        entries
            .try_reserve_exact(count)
            .map_err(|_| TopologyError::SizeOverflow)?;
        entries.resize(count, BigInt::ZERO);
        for (row, col, value) in sparse.triplets() {
            entries[row * cols + col] = value.clone();
        }
        let matrix = DenseMatrix::new(rows, cols, entries)?;
        Ok(Some(cache.get_or_init(|| matrix)))
    }

    fn validated(cell_counts: Vec<usize>, boundaries: Vec<SparseIntegerMatrix>) -> Self {
        let dense = (0..boundaries.len()).map(|_| OnceLock::new()).collect();
        Self {
            cell_counts,
            boundaries,
            dense,
        }
    }
}

impl Clone for CellularChains {
    fn clone(&self) -> Self {
        Self::validated(self.cell_counts.clone(), self.boundaries.clone())
    }
}

impl PartialEq for CellularChains {
    fn eq(&self, other: &Self) -> bool {
        self.cell_counts == other.cell_counts && self.boundaries == other.boundaries
    }
}

fn composite_vanishes(lower: &SparseIntegerMatrix, upper: &SparseIntegerMatrix) -> Result<bool> {
    let mut row = BTreeMap::<usize, BigInt>::new();
    for i in 0..lower.shape().0 {
        check_cancelled()?;
        for (middle, a) in lower.row(i).expect("valid row index") {
            check_cancelled()?;
            for (col, b) in upper.row(*middle).expect("validated consecutive shapes") {
                *row.entry(*col).or_default() += a * b;
            }
        }
        if row.values().any(|entry| !entry.is_zero()) {
            return Ok(false);
        }
        row.clear();
    }
    Ok(true)
}

pub(super) fn boundary_from_incidence<I: IntoIterator<Item = (usize, bool)>>(
    rows: usize,
    cols: usize,
    mut faces: impl FnMut(usize) -> I,
) -> Result<SparseIntegerMatrix> {
    let entries = (0..cols).flat_map(|col| {
        faces(col)
            .into_iter()
            .map(move |(row, negative)| (row, col, BigInt::from(if negative { -1 } else { 1 })))
    });
    Ok(SparseIntegerMatrix::from_triplets(rows, cols, entries)?)
}

pub(super) fn alternating_faces(
    faces: impl Iterator<Item = usize>,
) -> impl Iterator<Item = (usize, bool)> {
    faces.enumerate().map(|(i, face)| (face, i % 2 == 1))
}
