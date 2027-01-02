//! Approximate LDLᵀ factorization of the row Gram matrix for LLL pre-reduction.

use num_bigint::{BigInt, Sign};
use num_rational::BigRational;
use num_traits::ToPrimitive;
use symrs_core::check_cancelled;

const DECISION_MARGIN: f64 = 1e-10;
const MAX_COEFFICIENT: f64 = (1_u32 << 26) as f64;

pub(super) struct FloatingGso {
    scaled_rows: Vec<Vec<f64>>,
    coefficients: Vec<Vec<f64>>,
    squared_norms: Vec<f64>,
    row_min_norms: Vec<f64>,
    shift: u64,
    scale: f64,
    tolerance: f64,
    delta: f64,
    refresh_from: Option<usize>,
}

impl FloatingGso {
    pub(super) fn new(
        rows: &[Vec<BigInt>],
        delta: &BigRational,
    ) -> Result<Option<Self>, symrs_core::Cancelled> {
        let Some(delta) = delta.to_f64() else {
            return Ok(None);
        };
        if !(delta > 0.25 && delta < 1.0) {
            return Ok(None);
        }
        let bits = rows.iter().flatten().map(BigInt::bits).max().unwrap_or(0);
        if bits == 0 {
            return Ok(None);
        }
        let shift = bits.saturating_sub(500);
        let scale = 2.0_f64.powi(-(bits.min(500) as i32));
        let tolerance = 64.0 * f64::EPSILON * rows.len().max(rows[0].len()) as f64;
        Ok(Some(Self {
            scaled_rows: Vec::with_capacity(rows.len()),
            coefficients: Vec::with_capacity(rows.len()),
            squared_norms: Vec::with_capacity(rows.len()),
            row_min_norms: Vec::with_capacity(rows.len()),
            shift,
            scale,
            tolerance,
            delta,
            refresh_from: None,
        }))
    }

    fn scale_row(&self, row: &[BigInt]) -> Vec<f64> {
        row.iter()
            .map(|entry| {
                if self.shift == 0 {
                    entry.to_f64().unwrap() * self.scale
                } else {
                    let magnitude =
                        (entry.magnitude() >> self.shift).to_f64().unwrap() * self.scale;
                    if entry.sign() == Sign::Minus {
                        -magnitude
                    } else {
                        magnitude
                    }
                }
            })
            .collect()
    }
}

impl super::ApproximateGso for FloatingGso {
    type Scale = i64;

    fn ensure_row(
        &mut self,
        target: usize,
        rows: &[Vec<BigInt>],
    ) -> Result<bool, symrs_core::Cancelled> {
        while self.squared_norms.len() <= target {
            check_cancelled()?;
            let i = self.squared_norms.len();
            let scaled = self.scale_row(&rows[i]);
            let diag = dot(&scaled, &scaled);
            if !diag.is_finite() || diag <= 0.0 {
                return Ok(false);
            }
            let min_norm = self.tolerance * diag;
            let mut coefficients = Vec::with_capacity(i);
            let mut norm = diag;
            for (prev, prev_coefficients) in self.coefficients.iter().enumerate() {
                let mut cross = dot(&scaled, &self.scaled_rows[prev]);
                for ((&left, &right), &pivot) in coefficients
                    .iter()
                    .zip(prev_coefficients)
                    .zip(&self.squared_norms)
                {
                    cross -= left * right * pivot;
                }
                let coefficient = cross / self.squared_norms[prev];
                if !usable_coefficient(coefficient) {
                    return Ok(false);
                }
                coefficients.push(coefficient);
                norm -= coefficient * cross;
            }
            if !norm.is_finite() || norm <= min_norm {
                return Ok(false);
            }
            self.scaled_rows.push(scaled);
            self.coefficients.push(coefficients);
            self.squared_norms.push(norm);
            self.row_min_norms.push(min_norm);
        }
        Ok(true)
    }

    fn on_row_updated(&mut self, row: usize, rows: &[Vec<BigInt>]) {
        if row < self.scaled_rows.len() {
            self.scaled_rows[row] = self.scale_row(&rows[row]);
        }
    }

    fn on_rows_swapped(&mut self, left: usize, right: usize) {
        if right < self.scaled_rows.len() {
            self.scaled_rows.swap(left, right);
        }
        if let Some(cut) = self.refresh_from.take() {
            self.scaled_rows.truncate(cut);
            self.coefficients.truncate(cut);
            self.squared_norms.truncate(cut);
            self.row_min_norms.truncate(cut);
        }
    }

    /// Updates the approximate factorization, returning the exact integer row multiplier.
    fn size_reduce(&mut self, row: usize, source: usize) -> super::ReduceAction<i64> {
        let coefficient = self.coefficients[row][source];
        let rounded = coefficient.round();
        let remainder = coefficient - rounded;
        if 0.5 - remainder.abs() <= DECISION_MARGIN * coefficient.abs().max(1.0) {
            return super::ReduceAction::Undecided;
        }
        let scale = -rounded as i64;
        if scale != 0 {
            let (prefix, suffix) = self.coefficients.split_at_mut(row);
            for (entry, &previous) in suffix[0].iter_mut().zip(&prefix[source]) {
                *entry -= rounded * previous;
                if !usable_coefficient(*entry) {
                    return super::ReduceAction::Undecided;
                }
            }
            suffix[0][source] = remainder;
        }
        super::ReduceAction::Exact(scale)
    }

    /// Tests Lovász and updates the factorization if the adjacent rows should swap.
    fn swap_if_needed(&mut self, right: usize) -> Option<bool> {
        let left = right - 1;
        let coefficient = self.coefficients[right][left];
        let ratio = self.squared_norms[right] / self.squared_norms[left];
        let projected_ratio = ratio + coefficient * coefficient;
        if projected_ratio > self.delta + DECISION_MARGIN {
            return Some(false);
        }
        if projected_ratio >= self.delta - DECISION_MARGIN {
            return None;
        }

        let new_left = self.squared_norms[left] * projected_ratio;
        let new_right = self.squared_norms[right] / projected_ratio;
        let new_coefficient = coefficient / projected_ratio;
        if !new_left.is_finite()
            || !new_right.is_finite()
            || new_left <= 0.0
            || new_right <= 0.0
            || !usable_coefficient(new_coefficient)
        {
            return None;
        }
        let old_left = self.squared_norms[left];
        if left == 0 || new_left < old_left * 1e-4 {
            self.refresh_from = Some(left);
        }
        self.squared_norms[left] = new_left;
        self.squared_norms[right] = new_right;
        self.row_min_norms.swap(left, right);
        let (prefix, suffix) = self.coefficients.split_at_mut(right);
        prefix[left].swap_with_slice(&mut suffix[0][..left]);
        suffix[0][left] = new_coefficient;
        for row in &mut suffix[1..] {
            let new_right = row[left] - coefficient * row[right];
            let new_left = row[right] + new_coefficient * new_right;
            if !usable_coefficient(new_left) || !usable_coefficient(new_right) {
                return None;
            }
            row[left] = new_left;
            row[right] = new_right;
        }
        Some(true)
    }
}

fn dot(left: &[f64], right: &[f64]) -> f64 {
    left.iter()
        .zip(right)
        .map(|(left, right)| left * right)
        .sum()
}

fn usable_coefficient(coefficient: f64) -> bool {
    coefficient.is_finite() && coefficient.abs() < MAX_COEFFICIENT
}
