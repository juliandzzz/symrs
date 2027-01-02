//! Certified probabilistic REF on the projected lower Macaulay block.

use std::num::NonZeroU32;

use super::{Budget, Error, Field, SparseRow};
use crate::Zp64;
use crate::modular::ff_kernel::splitmix64;
use crate::sparse_zp64::{BlockPlan, add_product, residue};

pub(super) struct Sampler {
    seed: u64,
    s: NonZeroU32,
    batch: u128,
}

impl Sampler {
    pub(super) fn new(seed: u64, s: NonZeroU32) -> Self {
        Self { seed, s, batch: 0 }
    }

    pub(super) fn reduce(
        &mut self,
        field: Zp64,
        width: usize,
        rows: &mut [SparseRow<u64>],
        budget: &mut Budget,
    ) -> Result<(), Error> {
        if rows.iter().all(Vec::is_empty) {
            return Ok(());
        }
        let block = rows.len().isqrt().max(1);
        let zeros = self.zero_threshold(field, rows.len().div_ceil(block));
        let mut pivots = Vec::new();
        let mut mix = Accumulator::new(field, width);
        for chunk in rows.chunks(block) {
            if chunk.iter().all(Vec::is_empty) {
                continue;
            }
            let start = pivots.len();
            let mut misses = 0;
            // Demin, arXiv:2609.14433: count total, not consecutive, zero
            // reductions. Full block rank is sufficient to stop immediately.
            while misses < zeros && pivots.len() - start < chunk.len() {
                budget.steps(1)?;
                for row in chunk {
                    mix.add(self.draw(field.characteristic()), row)?;
                }
                let mut row = mix.remainder(&pivots, budget)?;
                if row.is_empty() {
                    misses += 1;
                } else {
                    Field::normalize(field, &mut row, budget)?;
                    pivots.push(row);
                }
            }
        }
        for i in (0..pivots.len()).rev() {
            let (prefix, suffix) = pivots.split_at_mut(i + 1);
            mix.add(1, &prefix[i])?;
            prefix[i] = mix.remainder(suffix, budget)?;
        }
        if !certify(field, width, mix, rows, pivots, budget)? {
            let free = BlockPlan::new(width, std::iter::empty()).expect("no fixed columns");
            // Keep the original Schur rows intact until the certificate passes.
            free.reduce(field, Vec::new(), rows, |n| budget.steps(n))?;
        }
        Ok(())
    }

    // For T blocks, Demin gives T / (p^(z-1)(p-1)) <= 2T/p^z.
    // Allocate 1/(b+1)^2 of the 2/p^s bound to batch b >= 1. This
    // estimates retry risk under independent uniform draws, not correctness.
    fn zero_threshold(&mut self, field: Zp64, blocks: usize) -> u64 {
        self.batch += 1; // at most usize::MAX batches in a trace
        let p = u128::from(field.characteristic());
        let ceil_log = |n: u128| if n <= 1 { 0 } else { (n - 1).ilog(p) + 1 };
        let rounds = self.batch + 1;
        let extra = rounds
            .checked_pow(2)
            .and_then(|n| n.checked_mul(blocks as u128))
            .map_or_else(|| ceil_log(blocks as u128) + 2 * ceil_log(rounds), ceil_log);
        u64::from(self.s.get()) + u64::from(extra)
    }

    fn draw(&mut self, p: u64) -> u64 {
        let reject = p.wrapping_neg() % p;
        loop {
            let x = splitmix64(&mut self.seed);
            if x >= reject {
                return x % p;
            }
        }
    }
}

// The sampled RREF L lies in rowspan(D) by construction. Check the reverse
// inclusion D = D[:,P] L exactly, P the pivot columns. Echelonizing only
// the coordinates D[:,P] recovers the *original* independent target indices
// and their leading columns: a trace must not replay random mixtures.
fn certify(
    field: Zp64,
    width: usize,
    scratch: Accumulator,
    rows: &mut [SparseRow<u64>],
    mut pivots: Vec<SparseRow<u64>>,
    budget: &mut Budget,
) -> Result<bool, Error> {
    let mut check = SpanCheck::new(scratch, &pivots);
    let mut coordinates = Vec::with_capacity(rows.len());
    for row in rows.iter() {
        let mut restricted = Vec::new();
        for &(j, c) in row {
            if check.term(j, c)? {
                restricted.push((j, c));
            }
        }
        if !check.vanishes(budget)? {
            return Ok(false);
        }
        coordinates.push(restricted);
    }
    let free = BlockPlan::new(width, std::iter::empty()).expect("no fixed columns");
    free.reduce(field, Vec::new(), &mut coordinates, |n| budget.steps(n))?;
    let mut owners = vec![0; width];
    for (i, row) in pivots.iter().enumerate() {
        owners[row[0].0] = i;
    }
    for (row, coordinate) in rows.iter_mut().zip(coordinates) {
        *row = match coordinate.first() {
            Some(&(j, _)) => std::mem::take(&mut pivots[owners[j]]),
            None => Vec::new(),
        };
    }
    Ok(true)
}

/// Test membership by multiplying streamed terms by a right nullspace basis.
/// No skipped target row or dense matrix of nullspace vectors is stored.
pub(super) struct SpanCheck<'a> {
    tails: Vec<Option<&'a [(usize, u64)]>>,
    sum: Accumulator,
    steps: usize,
}

impl<'a> SpanCheck<'a> {
    fn new(sum: Accumulator, pivots: &'a [SparseRow<u64>]) -> Self {
        let mut tails = vec![None; sum.values.len()];
        for row in pivots {
            tails[row[0].0] = Some(&row[1..]);
        }
        Self {
            tails,
            sum,
            steps: 0,
        }
    }

    pub(super) fn with_reducers(
        field: Zp64,
        width: usize,
        pivots: &'a [SparseRow<u64>],
        reducers: impl Iterator<Item = (usize, &'a SparseRow<u64>)>,
    ) -> Self {
        let mut check = Self::new(Accumulator::new(field, width), pivots);
        for (head, tail) in reducers {
            check.tails[head] = Some(tail);
        }
        check
    }

    pub(super) fn term(&mut self, j: usize, c: u64) -> Result<bool, Error> {
        self.steps += 1; // one charge per distinct input column
        if let Some(tail) = self.tails[j] {
            self.sum.add(self.sum.field.neg(c), tail)?;
            Ok(true)
        } else {
            self.sum.add(1, &[(j, c)])?;
            Ok(false)
        }
    }

    pub(super) fn vanishes(&mut self, budget: &mut Budget) -> Result<bool, Error> {
        budget.steps(std::mem::take(&mut self.steps))?;
        let p = self.sum.field.characteristic();
        Ok(self
            .sum
            .touched
            .drain(..)
            .all(|j| residue(std::mem::take(&mut self.sum.values[j]), p) == 0))
    }
}

// Shared delayed modular accumulation for random combinations and exact tests.
struct Accumulator {
    field: Zp64,
    values: Vec<u128>,
    touched: Vec<usize>,
}

impl Accumulator {
    fn new(field: Zp64, width: usize) -> Self {
        Self {
            field,
            values: vec![0; width],
            touched: Vec::new(),
        }
    }

    fn add(&mut self, factor: u64, row: &[(usize, u64)]) -> Result<(), Error> {
        symrs_core::check_cancelled()?;
        if factor != 0 {
            for &(j, c) in row {
                let slot = &mut self.values[j];
                if *slot == 0 {
                    self.touched.push(j);
                }
                add_product(slot, factor, c, self.field.characteristic());
            }
        }
        Ok(())
    }

    // Clear pivot columns while the random combination is still scattered.
    // Including the monic head in the update keeps every touched slot nonzero
    // as an integer, even when its residue vanishes, until the final gather.
    fn remainder(
        &mut self,
        pivots: &[SparseRow<u64>],
        budget: &mut Budget,
    ) -> Result<SparseRow<u64>, Error> {
        let p = self.field.characteristic();
        for pivot in pivots {
            let factor = residue(self.values[pivot[0].0], p);
            if factor != 0 {
                budget.steps(1)?;
                self.add(p - factor, pivot)?;
            }
        }
        self.touched.sort_unstable();
        Ok(self
            .touched
            .drain(..)
            .filter_map(|j| {
                let c = residue(
                    std::mem::take(&mut self.values[j]),
                    self.field.characteristic(),
                );
                (c != 0).then_some((j, c))
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::groebner::GroebnerLimits;

    #[test]
    fn failed_binary_sample_is_repaired_not_accepted() {
        let field = Zp64::new(2).unwrap();
        // Effective threshold = 1 + ceil(log2 1) + 2 ceil(log2 2) = 3.
        let seed = (0..100)
            .find(|&seed| {
                let mut probe = Sampler::new(seed, NonZeroU32::MIN);
                (0..3).all(|_| probe.draw(2) == 0)
            })
            .unwrap();
        let mut rows = vec![vec![(0, 1), (3, 1)]];
        let mut budget = Budget::new(GroebnerLimits::default());
        let mut sampler = Sampler::new(seed, NonZeroU32::MIN);
        sampler.reduce(field, 4, &mut rows, &mut budget).unwrap();
        assert_eq!(rows, [vec![(0, 1), (3, 1)]]);
    }

    #[test]
    fn zero_threshold_budgets_all_batches_and_short_blocks() {
        for p in [2, 3, 101, 65537] {
            let field = Zp64::new(p).unwrap();
            let mut sampler = Sampler::new(3, NonZeroU32::new(4).unwrap());
            for b in 1..=64u128 {
                let blocks = usize::try_from(b * 9 + 1).unwrap();
                let extra = sampler.zero_threshold(field, blocks) - 4;
                let scale = u128::from(field.characteristic()).pow(u32::try_from(extra).unwrap());
                assert!(scale >= blocks as u128 * (b + 1).pow(2));
            }
        }
    }
}
