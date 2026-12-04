//! Exact sensitivity, block sensitivity, and certificate complexity for Boolean outputs.

use super::{BooleanFunction, PARALLEL_CUBE_MIN, mask_cube_size, require_work_product};
use crate::{TcsError, TcsLimits};
use rayon::prelude::*;

/// Maximum pointwise sensitivity on each output fiber (zero for an empty fiber).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Sensitivity {
    zero: usize,
    one: usize,
}

/// Coordinates of one input sufficient to force its output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Certificate {
    input: usize,
    fixed_mask: usize,
}

impl Sensitivity {
    /// `s₀(f)`, the maximum over inputs with output false.
    pub fn zero(self) -> usize {
        self.zero
    }

    /// `s₁(f)`, the maximum over inputs with output true.
    pub fn one(self) -> usize {
        self.one
    }

    /// `s(f) = max(s₀(f), s₁(f))`.
    pub fn overall(self) -> usize {
        self.zero.max(self.one)
    }
}

impl Certificate {
    /// The point whose output this certificate proves.
    pub fn input(self) -> usize {
        self.input
    }

    /// Mask of the coordinates fixed to their values in [`Self::input`].
    pub fn fixed_mask(self) -> usize {
        self.fixed_mask
    }

    /// Number of fixed coordinates.
    pub fn size(self) -> usize {
        self.fixed_mask.count_ones() as usize
    }
}

impl BooleanFunction {
    /// `s(f)`, `s₀(f)` and `s₁(f)` from the incident edges in the truth table.
    ///
    /// # Errors
    ///
    /// Rejects a cube scan exceeding the given state or work limits.
    pub fn sensitivity(&self, limits: &TcsLimits) -> Result<Sensitivity, TcsError> {
        let n = self.variables();
        let count = self.values().len();
        limits.require_states(count)?;
        require_work_product(limits, &[count, n + 1])?;
        let at_point = |(x, &value): (usize, &bool)| {
            let s = (0..n)
                .filter(|&i| self.values()[x ^ (1 << i)] != value)
                .count();
            if value {
                Sensitivity { zero: 0, one: s }
            } else {
                Sensitivity { zero: s, one: 0 }
            }
        };
        let merge = |a: Sensitivity, b: Sensitivity| Sensitivity {
            zero: a.zero.max(b.zero),
            one: a.one.max(b.one),
        };
        Ok(if count >= PARALLEL_CUBE_MIN {
            self.values()
                .par_iter()
                .enumerate()
                .map(at_point)
                .reduce(Sensitivity::default, merge)
        } else {
            self.values()
                .iter()
                .enumerate()
                .map(at_point)
                .fold(Sensitivity::default(), merge)
        })
    }

    /// Largest number of pairwise disjoint nonempty sensitive blocks at `input`.
    ///
    /// # Errors
    ///
    /// Rejects an out-of-cube input or a search exceeding the given state or work limits.
    pub fn block_sensitivity_at(
        &self,
        input: usize,
        limits: &TcsLimits,
    ) -> Result<usize, TcsError> {
        self.require_point(input)?;
        self.require_block_search(1, limits)?;
        let mut best = vec![0; self.values().len()];
        Ok(block_sensitivity_at(self.values(), input, &mut best))
    }

    /// Maximum block sensitivity over the cube, by exact disjoint-mask packing.
    ///
    /// # Errors
    ///
    /// Rejects a search exceeding the given state or work limits.
    pub fn block_sensitivity(&self, limits: &TcsLimits) -> Result<usize, TcsError> {
        let count = self.values().len();
        self.require_block_search(count, limits)?;
        let mut best = vec![0; count];
        Ok((0..count)
            .map(|x| block_sensitivity_at(self.values(), x, &mut best))
            .max()
            .unwrap_or(0))
    }

    /// A minimum certificate at `input`, with deterministic mask tie-breaking.
    ///
    /// # Errors
    ///
    /// Rejects an out-of-cube input or a search exceeding the given state or work limits.
    pub fn certificate_at(
        &self,
        input: usize,
        limits: &TcsLimits,
    ) -> Result<Certificate, TcsError> {
        self.require_point(input)?;
        self.require_certificate_search(1, limits)?;
        let mut bad_submask = vec![false; self.values().len()];
        Ok(certificate_at(self.values(), input, &mut bad_submask))
    }

    /// Returns a minimum certificate at a worst-case input; its size is `C(f)`.
    ///
    /// # Errors
    ///
    /// Rejects a search exceeding the given state or work limits.
    pub fn certificate_complexity(&self, limits: &TcsLimits) -> Result<Certificate, TcsError> {
        let count = self.values().len();
        self.require_certificate_search(count, limits)?;
        let mut bad_submask = vec![false; count];
        let mut worst = certificate_at(self.values(), 0, &mut bad_submask);
        for input in 1..count {
            let candidate = certificate_at(self.values(), input, &mut bad_submask);
            if candidate.size() > worst.size() {
                worst = candidate;
            }
        }
        Ok(worst)
    }

    /// Independently checks that fixing `fixed_mask` at `input` forces its output.
    /// This does not claim that the mask is minimum.
    ///
    /// # Errors
    ///
    /// Rejects an out-of-cube point or mask, or exhausted state or work limits.
    pub fn verify_certificate(
        &self,
        input: usize,
        fixed_mask: usize,
        limits: &TcsLimits,
    ) -> Result<bool, TcsError> {
        let value = self.require_point(input)?;
        let full = self.values().len() - 1;
        if fixed_mask > full {
            return Err(TcsError::InvalidInput(
                "certificate mask lies outside the cube",
            ));
        }
        let free = full ^ fixed_mask;
        let completions = mask_cube_size(free.count_ones() as usize)?;
        limits.require_states(completions)?;
        limits.require_work(completions)?;
        Ok(submasks(free).all(|delta| self.values()[input ^ delta] == value))
    }

    fn require_point(&self, input: usize) -> Result<bool, TcsError> {
        self.values()
            .get(input)
            .copied()
            .ok_or(TcsError::InvalidInput("input point lies outside the cube"))
    }

    fn require_block_search(&self, points: usize, limits: &TcsLimits) -> Result<(), TcsError> {
        let states = self.values().len();
        limits.require_states(states)?;
        // Per point: one skip branch per mask and (3^n-1)/2 submasks containing its pivot.
        let packed = 3_usize
            .checked_pow(self.variables() as u32)
            .and_then(|n| states.checked_add(n / 2))
            .ok_or(TcsError::LimitExceeded("block sensitivity search"))?;
        require_work_product(limits, &[points, packed])
    }

    fn require_certificate_search(
        &self,
        points: usize,
        limits: &TcsLimits,
    ) -> Result<(), TcsError> {
        let states = self.values().len();
        limits.require_states(states)?;
        require_work_product(limits, &[points, states, self.variables() + 2])
    }
}

fn block_sensitivity_at(values: &[bool], input: usize, best: &mut [usize]) -> usize {
    for available in 1..best.len() {
        let pivot = available.isolate_lowest_one();
        let rest = available ^ pivot;
        let mut count = best[rest];
        for sub in submasks(rest) {
            if values[input ^ (pivot | sub)] != values[input] {
                count = count.max(1 + best[rest ^ sub]);
            }
        }
        best[available] = count;
    }
    best[best.len() - 1]
}

fn certificate_at(values: &[bool], input: usize, bad_submask: &mut [bool]) -> Certificate {
    for (delta, bad) in bad_submask.iter_mut().enumerate() {
        *bad = values[input ^ delta] != values[input];
    }
    // The Boolean subset zeta transform marks every mask containing an output-changing flip.
    for coordinate in 0..values.len().trailing_zeros() {
        for chunk in bad_submask.chunks_exact_mut(2 << coordinate) {
            let (without, with) = chunk.split_at_mut(chunk.len() / 2);
            for (dst, src) in with.iter_mut().zip(without) {
                *dst |= *src;
            }
        }
    }
    let mut free = 0_usize;
    for (mask, &is_bad) in bad_submask.iter().enumerate() {
        if !is_bad && mask.count_ones() > free.count_ones() {
            free = mask;
        }
    }
    Certificate {
        input,
        fixed_mask: (values.len() - 1) ^ free,
    }
}

fn submasks(mask: usize) -> impl Iterator<Item = usize> {
    std::iter::successors(Some(mask), move |&sub| (sub != 0).then(|| (sub - 1) & mask))
}
