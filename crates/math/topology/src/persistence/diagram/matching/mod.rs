//! Perfect matchings on finite diagrams augmented with diagonal copies.

use crate::{Result, TopologyError};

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
        let i = candidates.partition_point(|&radius| {
            let rows_by_col = minimize_assignment(self.size, |i, j| {
                f64::from(u8::from(self.cost(i, j) > radius))
            });
            rows_by_col
                .iter()
                .enumerate()
                .any(|(j, &i)| self.cost(i, j) > radius)
        });
        Ok(candidates[i])
    }

    pub(super) fn wasserstein_costs(&self, scale: f64, order: f64) -> Vec<f64> {
        if self.left.is_empty() || self.right.is_empty() {
            return self
                .left
                .iter()
                .chain(self.right)
                .map(diagonal_cost)
                .collect();
        }
        // A bottleneck-feasible assignment costs at most `size` after rescaling.
        let prohibit = self.size as f64 + 1.0;
        let rows_by_col = minimize_assignment(self.size, |i, j| {
            (self.cost(i, j) / scale).powf(order).min(prohibit)
        });
        rows_by_col
            .into_iter()
            .enumerate()
            .map(|(j, i)| self.cost(i, j))
            .collect()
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

/// Hungarian primal-dual assignment; the returned element at each column is its row.
fn minimize_assignment(size: usize, cost: impl Fn(usize, usize) -> f64) -> Vec<usize> {
    let mut row_dual = vec![0.0; size + 1];
    let mut col_dual = vec![0.0; size + 1];
    let mut rows_by_col = vec![0; size + 1];
    let mut previous = vec![0; size + 1];
    let mut slack = vec![0.0; size + 1];
    let mut visited = vec![false; size + 1];
    for row in 1..=size {
        rows_by_col[0] = row;
        slack.fill(f64::INFINITY);
        visited.fill(false);
        let mut col = 0;
        loop {
            visited[col] = true;
            let active = rows_by_col[col];
            let mut delta = f64::INFINITY;
            let mut next_col = 0;
            for j in 1..=size {
                if !visited[j] {
                    let reduced = cost(active - 1, j - 1) - row_dual[active] - col_dual[j];
                    if reduced < slack[j] {
                        slack[j] = reduced;
                        previous[j] = col;
                    }
                    if slack[j] < delta {
                        delta = slack[j];
                        next_col = j;
                    }
                }
            }
            for j in 0..=size {
                if visited[j] {
                    row_dual[rows_by_col[j]] += delta;
                    col_dual[j] -= delta;
                } else {
                    slack[j] -= delta;
                }
            }
            col = next_col;
            if rows_by_col[col] == 0 {
                break;
            }
        }
        while col != 0 {
            let prev = previous[col];
            rows_by_col[col] = rows_by_col[prev];
            col = prev;
        }
    }
    rows_by_col[1..].iter().map(|&row| row - 1).collect()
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
            let rows = minimize_assignment(5, cost);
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
