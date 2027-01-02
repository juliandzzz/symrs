//! Perfect matchings on finite diagrams augmented with diagonal copies.

use crate::{Result, TopologyError};
use symrs_core::graph::{AssignmentError, WeightedGraph};

pub(super) struct MatchingCosts<'a> {
    left: &'a [(f64, f64)],
    right: &'a [(f64, f64)],
    size: usize,
}

impl<'a> MatchingCosts<'a> {
    pub(super) fn new(left: &'a [(f64, f64)], right: &'a [(f64, f64)]) -> Result<Self> {
        let size = left
            .len()
            .checked_add(right.len())
            .ok_or(TopologyError::SizeOverflow)?;
        Ok(Self { left, right, size })
    }

    pub(super) fn bottleneck(&self) -> Result<f64> {
        if self.left.is_empty() || self.right.is_empty() {
            return Ok(self
                .left
                .iter()
                .chain(self.right)
                .map(diagonal_cost)
                .fold(0.0, f64::max));
        }
        let capacity = self
            .left
            .len()
            .checked_mul(self.right.len())
            .and_then(|n| n.checked_add(self.size))
            .and_then(|n| n.checked_add(1))
            .ok_or(TopologyError::SizeOverflow)?;
        let mut candidates = Vec::new();
        candidates
            .try_reserve_exact(capacity)
            .map_err(|_| TopologyError::SizeOverflow)?;
        candidates.push(0.0);
        candidates.extend(self.left.iter().chain(self.right).map(diagonal_cost));
        for a in self.left {
            candidates.extend(self.right.iter().map(|b| point_cost(a, b)));
        }
        candidates.sort_unstable_by(f64::total_cmp);
        let (mut low, mut high) = (0, candidates.len() - 1);
        while low < high {
            let mid = low + (high - low) / 2;
            let radius = candidates[mid];
            let graph = WeightedGraph::new(self.size, |i, j| {
                (self.cost(i, j) <= radius).then_some(0_i128)
            });
            if graph
                .minimum_assignment()
                .map_err(matching_error)?
                .is_some()
            {
                high = mid;
            } else {
                low = mid + 1;
            }
        }
        Ok(candidates[low])
    }

    pub(super) fn wasserstein_costs(&self, scale: f64, order: f64) -> Result<Vec<f64>> {
        if self.left.is_empty() || self.right.is_empty() {
            return Ok(self
                .left
                .iter()
                .chain(self.right)
                .map(diagonal_cost)
                .collect());
        }
        // A bottleneck-feasible assignment costs at most `size` after rescaling.
        let prohibit = self.size as f64 + 1.0;
        let graph = WeightedGraph::new(self.size, |i, j| {
            Some((self.cost(i, j) / scale).powf(order).min(prohibit))
        });
        let rows_by_col = graph
            .minimum_assignment()
            .map_err(matching_error)?
            .expect("the augmented cost matrix is complete");
        Ok(rows_by_col
            .into_iter()
            .enumerate()
            .map(|(j, i)| self.cost(i, j))
            .collect())
    }

    fn cost(&self, row: usize, col: usize) -> f64 {
        match (self.left.get(row), self.right.get(col)) {
            (Some(a), Some(b)) => point_cost(a, b),
            (Some(a), None) => diagonal_cost(a),
            (None, Some(b)) => diagonal_cost(b),
            (None, None) => 0.0,
        }
    }
}

fn point_cost(&(a, b): &(f64, f64), &(c, d): &(f64, f64)) -> f64 {
    (a - c).abs().max((b - d).abs())
}

fn diagonal_cost(&(birth, death): &(f64, f64)) -> f64 {
    let span = death - birth;
    if span.is_finite() {
        span * 0.5
    } else {
        death * 0.5 - birth * 0.5
    }
}

fn matching_error(error: AssignmentError) -> TopologyError {
    match error {
        AssignmentError::Cancelled(e) => e.into(),
        AssignmentError::SizeOverflow => TopologyError::SizeOverflow,
        AssignmentError::InvalidCost => TopologyError::InvalidDistanceMatrix,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hungarian_matches_exhaustive_search() {
        for seed in 0..50_u32 {
            let cost = |row: usize, col: usize| {
                let r = u32::try_from(row).unwrap() + 1;
                let c = u32::try_from(col).unwrap() + 1;
                f64::from((r * r * (c + seed) + c * c * (3 + seed)) % (7 + seed))
            };
            let rows = WeightedGraph::new(5, |i, j| Some(cost(i, j)))
                .minimum_assignment()
                .unwrap()
                .unwrap();
            let found: f64 = rows
                .iter()
                .enumerate()
                .map(|(col, &row)| cost(row, col))
                .sum();
            assert_eq!(found, brute_force(0, 0, &cost));
        }
    }

    fn brute_force(col: usize, used: u8, cost: &impl Fn(usize, usize) -> f64) -> f64 {
        if col == 5 {
            return 0.0;
        }
        (0..5)
            .filter(|&row| used & (1 << row) == 0)
            .map(|row| cost(row, col) + brute_force(col + 1, used | (1 << row), cost))
            .fold(f64::INFINITY, f64::min)
    }
}
