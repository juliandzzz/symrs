//! Tier-3 certified dyadic interval LDLᵀ Gram–Schmidt reduction and LLL integer-relation search.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs_core::check_cancelled;

use super::{ExactReductionError, LllRows, LllTier};
use crate::ball::dyadic::{Dyadic, Scale, div_floor};
use crate::ball::{RealBall, div_ceil};
use crate::high_precision::{BinaryPrecision, MAX_BINARY_PRECISION_BITS};

/// Adaptive precision schedule for Tier-3 certified dyadic interval Gram–Schmidt.
pub(super) fn ball_precision_schedule(rows: &[Vec<BigInt>]) -> Vec<BinaryPrecision> {
    let max_bits = rows.iter().flatten().map(BigInt::bits).max().unwrap_or(64);
    let cap = MAX_BINARY_PRECISION_BITS;
    let target = ((max_bits.saturating_mul(2).saturating_add(256)).min(u64::from(cap)) as u32)
        .max(512)
        .min(cap);
    let mut schedule = Vec::new();
    let mut bits = 512_u32.min(cap);
    while bits < target {
        if let Ok(prec) = BinaryPrecision::new(bits) {
            schedule.push(prec);
        }
        bits = bits.saturating_mul(2).min(target);
    }
    if let Ok(prec) = BinaryPrecision::new(target) {
        schedule.push(prec);
    }
    schedule
}

/// Lazy certified dyadic interval LDLᵀ GSO on a single power-of-two grid.
pub(super) struct BallGso {
    coefficients: Vec<Vec<Dyadic>>,
    squared_norms: Vec<Dyadic>,
    delta: Dyadic,
    grid: Scale,
}

impl BallGso {
    pub(super) fn new(rank: usize, delta: &BigRational, precision: BinaryPrecision) -> Self {
        let grid = Scale::new(precision.bits());
        Self {
            coefficients: Vec::with_capacity(rank),
            squared_norms: Vec::with_capacity(rank),
            delta: grid.enclose_rational(delta),
            grid,
        }
    }

    /// Rigorously certifies exact LLL-reducedness via outward-rounded dyadic intervals.
    /// Returns `Ok(true)` only when every `|mu| < 1/2` and every Lovász inequality holds
    /// strictly; exact half-ties or Lovász equalities return `Ok(false)` for exact verification.
    pub(super) fn verify_lll_reduced(
        rows: &[Vec<BigInt>],
        delta: &BigRational,
    ) -> Result<bool, symrs_core::Cancelled> {
        use super::ApproximateGso as _;
        if rows.len() <= 1 {
            return Ok(true);
        }
        for precision in ball_precision_schedule(rows) {
            let mut gso = Self::new(rows.len(), delta, precision);
            if !gso.ensure_row(rows.len() - 1, rows)? {
                continue;
            }
            let half = BigInt::one() << (gso.grid.bits - 1);
            let neg_half = -&half;
            let mut certified = true;
            for row in 1..rows.len() {
                check_cancelled()?;
                if gso.coefficients[row]
                    .iter()
                    .any(|mu| mu.lo <= neg_half || mu.hi >= half)
                {
                    certified = false;
                    break;
                }
                let left = row - 1;
                let mu = &gso.coefficients[row][left];
                let b_left = &gso.squared_norms[left];
                let b_right = &gso.squared_norms[row];
                let mu_sq = gso.grid.mul(mu, mu);
                let rhs = gso.grid.mul(&gso.delta.clone().sub(mu_sq), b_left);
                if b_right.lo <= rhs.hi {
                    certified = false;
                    break;
                }
            }
            if certified {
                return Ok(true);
            }
        }
        Ok(false)
    }
}

impl super::ApproximateGso for BallGso {
    type Scale = BigInt;

    fn ensure_row(
        &mut self,
        target: usize,
        rows: &[Vec<BigInt>],
    ) -> Result<bool, symrs_core::Cancelled> {
        let bits = self.grid.bits;
        while self.squared_norms.len() <= target {
            check_cancelled()?;
            let i = self.squared_norms.len();
            let row = &rows[i];
            let dot = |other: &[BigInt]| Dyadic::point(super::gso::integer_dot(row, other) << bits);
            let mut norm = dot(row);
            let mut coefficients = Vec::with_capacity(i);
            for (prev, prev_coefficients) in self.coefficients.iter().enumerate() {
                let mut cross = dot(&rows[prev]);
                for ((left, right), pivot) in coefficients
                    .iter()
                    .zip(prev_coefficients)
                    .zip(&self.squared_norms)
                {
                    cross = cross.sub(self.grid.mul(&self.grid.mul(left, right), pivot));
                }
                let coefficient = divide_by_positive(&cross, &self.squared_norms[prev], bits);
                norm = norm.sub(self.grid.mul(&coefficient, &cross));
                coefficients.push(coefficient);
            }
            if !norm.lo.is_positive() {
                return Ok(false);
            }
            self.coefficients.push(coefficients);
            self.squared_norms.push(norm);
        }
        Ok(true)
    }

    fn size_reduce(&mut self, row: usize, source: usize) -> super::ReduceAction<BigInt> {
        let bits = self.grid.bits;
        if let Some(q) = certified_nearest_integer(&self.coefficients[row][source], bits) {
            if !q.is_zero() {
                let (prefix, suffix) = self.coefficients.split_at_mut(row);
                for (entry, previous) in suffix[0].iter_mut().zip(&prefix[source]) {
                    *entry = entry.clone().sub(previous.mul_integer(&q));
                }
                let shift = &q << bits;
                let mu = &mut suffix[0][source];
                mu.lo -= &shift;
                mu.hi -= shift;
            }
            return super::ReduceAction::Exact(-q);
        }
        // Even if the interval straddles a half-integer, a strictly signed large interval
        // yields an exact integer step that shrinks the row norm before refreshing intervals.
        // Only take a partial integer step when the interval is too wide to decide the nearest
        // integer; tight intervals at exact half-integer ties belong to the exact tier.
        let mu = &self.coefficients[row][source];
        let half = BigInt::one() << (bits - 1);
        if &mu.hi - &mu.lo >= half {
            if mu.lo.is_positive() {
                let q = &mu.lo >> bits;
                if !q.is_zero() {
                    return super::ReduceAction::Partial(-q);
                }
            } else if mu.hi.is_negative() {
                let q = (-&mu.hi) >> bits;
                if !q.is_zero() {
                    return super::ReduceAction::Partial(q);
                }
            }
        }
        super::ReduceAction::Undecided
    }

    fn swap_if_needed(&mut self, right: usize) -> Option<bool> {
        let left = right - 1;
        let grid = &self.grid;
        let mu = self.coefficients[right][left].clone();
        let b_left = &self.squared_norms[left];
        let b_right = &self.squared_norms[right];
        let mu_squared = grid.mul(&mu, &mu);
        let rhs = grid.mul(&self.delta.clone().sub(mu_squared.clone()), b_left);
        if b_right.lo > rhs.hi {
            return Some(false);
        }
        if b_right.hi >= rhs.lo {
            return None;
        }
        let new_left = b_right.clone().add(grid.mul(&mu_squared, b_left));
        if !new_left.lo.is_positive() {
            return None;
        }
        let new_mu = divide_by_positive(&grid.mul(&mu, b_left), &new_left, grid.bits);
        let new_right = divide_by_positive(&grid.mul(b_left, b_right), &new_left, grid.bits);
        if !new_right.lo.is_positive() {
            return None;
        }
        self.squared_norms[left] = new_left;
        self.squared_norms[right] = new_right;
        let (prefix, suffix) = self.coefficients.split_at_mut(right);
        prefix[left].swap_with_slice(&mut suffix[0][..left]);
        suffix[0][left] = new_mu.clone();
        for row in &mut suffix[1..] {
            let new_r = row[left].clone().sub(grid.mul(&mu, &row[right]));
            row[left] = row[right].clone().add(grid.mul(&new_mu, &new_r));
            row[right] = new_r;
        }
        Some(true)
    }
}

// A positive pivot preserves numerator order. Each endpoint’s sign determines
// which end of the pivot interval gives the outward quotient.
fn divide_by_positive(value: &Dyadic, pivot: &Dyadic, bits: u32) -> Dyadic {
    debug_assert!(pivot.lo.is_positive());
    let lower_divisor = if value.lo.is_negative() {
        &pivot.lo
    } else {
        &pivot.hi
    };
    let upper_divisor = if value.hi.is_negative() {
        &pivot.hi
    } else {
        &pivot.lo
    };
    Dyadic {
        lo: div_floor(&(&value.lo << bits), lower_divisor),
        hi: div_ceil(&(&value.hi << bits), upper_divisor),
    }
}

// Strict containment in a single rounding cell leaves half ties to the exact tier.
fn certified_nearest_integer(value: &Dyadic, bits: u32) -> Option<BigInt> {
    let half = BigInt::one() << (bits - 1);
    let q = (&value.lo + &half) >> bits;
    let center = &q << bits;
    (value.lo > &center - &half && value.hi < center + half).then_some(q)
}

/// Options for LLL-based integer-relation search over certified real enclosures.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IntegerRelationConfig {
    /// Binary scaling exponent `B` (`scale = 2^B`). Defaults to `3/4` of the
    /// minimum input precision when `None`.
    pub scale_bits: Option<u32>,
    /// Optional upper bound on `sum_i c_i^2` for accepted relations (`None` = unbounded).
    pub max_squared_norm: Option<u128>,
}

/// Outcome of a 4-tier LLL integer-relation search.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IntegerRelationResult {
    /// Primitive integer relation vector `c` whose certified enclosure `sum c_i x_i` contains 0.
    pub relation: Vec<BigInt>,
    /// Highest LLL tier required to complete the basis reduction.
    pub tier: LllTier,
}

/// Search for a short nontrivial integer relation `sum_i c_i * x_i = 0` among
/// certified real enclosures using the 4-tier LLL pipeline.
///
/// Containment of zero in `sum_i c_i * values[i]` is a necessary condition;
/// callers requiring unconditional proofs must certify the returned relation
/// algebraically.
pub fn find_integer_relation_lll(
    values: &[RealBall],
    config: IntegerRelationConfig,
) -> Result<Option<IntegerRelationResult>, ExactReductionError> {
    let n = values.len();
    if n < 2 {
        return Ok(None);
    }
    let eval_prec = values
        .iter()
        .map(RealBall::precision)
        .min_by_key(|p| p.bits())
        .expect("at least two values");
    let scale_bits = config
        .scale_bits
        .unwrap_or_else(|| (eval_prec.bits() * 3 / 4).max(16));
    let (rows, tier) =
        reduced_relation_rows(values.iter().map(|value| [value.midpoint()]), scale_bits)?;
    let mut candidates: Vec<_> = rows
        .into_iter()
        .map(|coeffs| {
            let norm_sq: BigInt = coeffs.iter().map(|c| c * c).sum();
            (norm_sq, coeffs)
        })
        .collect();
    candidates.sort_by(|a, b| a.0.cmp(&b.0));
    for (norm_sq, mut coeffs) in candidates {
        check_cancelled()?;
        if config
            .max_squared_norm
            .is_some_and(|bound| norm_sq > BigInt::from(bound))
        {
            continue;
        }
        let linear_comb = RealBall::sum(
            coeffs.iter().zip(values).map(|(c, v)| v.mul_int(c.clone())),
            eval_prec,
        );
        if linear_comb.contains_zero() {
            if coeffs
                .iter()
                .find(|c| !c.is_zero())
                .is_some_and(Signed::is_negative)
            {
                for c in &mut coeffs {
                    *c = -&*c;
                }
            }
            return Ok(Some(IntegerRelationResult {
                relation: coeffs,
                tier,
            }));
        }
    }
    Ok(None)
}

/// The identity block becomes the unimodular transform itself: its rows are
/// primitive coefficient vectors in reduction order, with no second matrix.
pub(crate) fn reduced_relation_rows<'a, const D: usize>(
    coordinates: impl ExactSizeIterator<Item = [&'a BigRational; D]>,
    bits: u32,
) -> Result<(Vec<Vec<BigInt>>, LllTier), ExactReductionError> {
    let n = coordinates.len();
    let scale = BigInt::one() << bits;
    let mut rows = Vec::with_capacity(n);
    for (i, parts) in coordinates.enumerate() {
        check_cancelled()?;
        let mut row = vec![BigInt::zero(); n + D];
        row[i] = BigInt::one();
        for (entry, part) in row[n..].iter_mut().zip(parts) {
            *entry = (part * &scale).round().to_integer();
        }
        rows.push(row);
    }
    let delta = BigRational::new(3.into(), 4.into());
    let (_, tier) = LllRows::basis_only(&mut rows).reduce_4tier(&delta)?;
    for row in &mut rows {
        row.truncate(n);
    }
    Ok((rows, tier))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn positive_pivot_division_rounds_both_ends_outward() {
        let pivot = Dyadic {
            lo: 3.into(),
            hi: 5.into(),
        };
        for (lo, hi, lower, upper) in [(-7, -3, -38, -9), (-7, 3, -38, 16), (3, 7, 9, 38)] {
            let value = Dyadic {
                lo: lo.into(),
                hi: hi.into(),
            };
            let quotient = divide_by_positive(&value, &pivot, 4);
            assert_eq!(quotient.lo, BigInt::from(lower));
            assert_eq!(quotient.hi, BigInt::from(upper));
        }
    }

    #[test]
    fn open_rounding_cells_reject_ties_at_either_end() {
        for integer in [-2, 0, 3] {
            let center = BigInt::from(integer * 16);
            let nearest = |lo: i32, hi: i32| {
                let value = Dyadic {
                    lo: &center + lo,
                    hi: &center + hi,
                };
                certified_nearest_integer(&value, 4)
            };
            assert_eq!(nearest(-7, 7), Some(integer.into()));
            assert_eq!(nearest(-8, 7), None);
            assert_eq!(nearest(-7, 8), None);
            assert_eq!(nearest(-9, 9), None);
        }
    }
}
