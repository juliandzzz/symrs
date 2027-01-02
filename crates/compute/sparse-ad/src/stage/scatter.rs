//! Compile an affine stream of repeated COO coordinates into reusable CSR slots.

use symrs_core::check_cancelled;

use crate::ad::SparsityPattern;

use super::StageError;

/// Canonical global CSR with a destination for every mapped local entry.
pub struct ScatterPlan {
    pattern: SparsityPattern,
    destinations: Vec<usize>,
}

impl ScatterPlan {
    pub fn pattern(&self) -> &SparsityPattern {
        &self.pattern
    }

    /// Overwrite CSR values with the sum of all contributions in stage order.
    /// No allocations. Cancellation or nonfinite arithmetic may leave partial sums.
    pub fn scatter(&self, local: &[f64], global: &mut [f64]) -> Result<(), StageError> {
        check_cancelled()?;
        let nnz = self.pattern.column_indices().len();
        if local.len() != self.destinations.len() || global.len() != nnz {
            return Err(StageError::ScatterSize {
                local: self.destinations.len(),
                global: nnz,
            });
        }
        global.fill(0.0);
        for (&value, &dst) in local.iter().zip(&self.destinations) {
            check_cancelled()?;
            global[dst] += value;
            if !global[dst].is_finite() {
                return Err(StageError::NonFinite(dst));
            }
        }
        Ok(())
    }

    pub(super) fn build(
        rows: usize,
        cols: usize,
        count: usize,
        entries: impl Iterator<Item = (usize, usize)>,
    ) -> Result<Self, StageError> {
        let (pattern, destinations) = SparsityPattern::scatter_slots(rows, cols, count, entries)?;
        Ok(Self {
            pattern,
            destinations,
        })
    }
}
