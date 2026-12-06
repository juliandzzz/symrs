//! Approximate LDLᵀ factorization of the row Gram matrix for LLL pre-reduction.

use num_bigint::{BigInt, Sign};
use num_rational::BigRational;
use num_traits::ToPrimitive;

const DECISION_MARGIN: f64 = 1e-10;
const MAX_COEFFICIENT: f64 = (1_u32 << 26) as f64;

pub(super) struct FloatingGso {
    coefficients: Vec<Vec<f64>>,
    squared_norms: Vec<f64>,
    min_norm: f64,
    delta: f64,
}

impl FloatingGso {
    pub(super) fn compute(rows: &[Vec<BigInt>], delta: &BigRational) -> Option<Self> {
        let delta = delta.to_f64()?;
        if !(delta > 0.25 && delta < 1.0) {
            return None;
        }
        let rows = scaled_rows(rows);
        let diagonal: Vec<_> = rows.iter().map(|row| dot(row, row)).collect();
        let max_norm = diagonal.iter().copied().fold(0.0, f64::max);
        let tolerance = 64.0 * f64::EPSILON * rows.len().max(rows[0].len()) as f64;
        let min_norm = tolerance * max_norm;
        let mut gso = Self {
            coefficients: Vec::with_capacity(rows.len()),
            squared_norms: Vec::with_capacity(rows.len()),
            min_norm,
            delta,
        };
        for (i, row) in rows.iter().enumerate() {
            let mut coefficients = Vec::with_capacity(i);
            let mut norm = diagonal[i];
            for (prev, prev_coefficients) in gso.coefficients.iter().enumerate() {
                let mut cross = dot(row, &rows[prev]);
                for ((&left, &right), &pivot) in coefficients
                    .iter()
                    .zip(prev_coefficients)
                    .zip(&gso.squared_norms)
                {
                    cross -= left * right * pivot;
                }
                let coefficient = cross / gso.squared_norms[prev];
                if !usable_coefficient(coefficient) {
                    return None;
                }
                coefficients.push(coefficient);
                norm -= coefficient * cross;
            }
            if !gso.usable_norm(norm) {
                return None;
            }
            gso.coefficients.push(coefficients);
            gso.squared_norms.push(norm);
        }
        Some(gso)
    }

    /// Updates the approximate factorization, returning the exact integer row multiplier.
    pub(super) fn size_reduce(&mut self, row: usize, source: usize) -> Option<i64> {
        let coefficient = self.coefficients[row][source];
        let rounded = coefficient.round();
        let remainder = coefficient - rounded;
        if 0.5 - remainder.abs() <= DECISION_MARGIN * coefficient.abs().max(1.0) {
            return None;
        }
        let scale = -rounded as i64;
        if scale != 0 {
            let (prefix, suffix) = self.coefficients.split_at_mut(row);
            for (entry, &previous) in suffix[0].iter_mut().zip(&prefix[source]) {
                *entry -= rounded * previous;
                if !usable_coefficient(*entry) {
                    return None;
                }
            }
            suffix[0][source] = remainder;
        }
        Some(scale)
    }

    /// Tests Lovász and updates the factorization if the adjacent rows should be swapped.
    pub(super) fn swap_if_needed(&mut self, right: usize) -> Option<bool> {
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
        if !self.usable_norm(new_left)
            || !self.usable_norm(new_right)
            || !usable_coefficient(new_coefficient)
        {
            return None;
        }
        self.squared_norms[left] = new_left;
        self.squared_norms[right] = new_right;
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

    fn usable_norm(&self, norm: f64) -> bool {
        norm.is_finite() && norm > self.min_norm
    }
}

fn scaled_rows(rows: &[Vec<BigInt>]) -> Vec<Vec<f64>> {
    // A common binary exponent preserves all GSO coefficients and keeps the Gram products finite.
    let bits = rows.iter().flatten().map(BigInt::bits).max().unwrap();
    let shift = bits.saturating_sub(500);
    let scale = 2.0_f64.powi(-(bits.min(500) as i32));
    rows.iter()
        .map(|row| {
            row.iter()
                .map(|entry| {
                    if shift == 0 {
                        entry.to_f64().unwrap() * scale
                    } else {
                        let magnitude = (entry.magnitude() >> shift).to_f64().unwrap() * scale;
                        if entry.sign() == Sign::Minus {
                            -magnitude
                        } else {
                            magnitude
                        }
                    }
                })
                .collect()
        })
        .collect()
}

fn dot(left: &[f64], right: &[f64]) -> f64 {
    left.iter()
        .zip(right)
        .map(|(left, right)| left * right)
        .sum()
}

fn usable_coefficient(coefficient: f64) -> bool {
    coefficient.abs() < MAX_COEFFICIENT
}
