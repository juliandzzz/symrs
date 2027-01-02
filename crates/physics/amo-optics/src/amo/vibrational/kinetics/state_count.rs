use num_bigint::BigUint;
use num_traits::{One, Zero};
use symrs_core::{Expr, WorkGuard, check_cancelled};

use super::super::domain::positive;
use super::super::{Result, VibrationalError};
use super::rrkm_rate;

/// Resource caps for exact integer vibrational state counting.
#[derive(Clone, Copy, Debug)]
pub struct StateCountLimits {
    max_bins: usize,
    max_updates: usize,
}

impl Default for StateCountLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

impl StateCountLimits {
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_bins: usize::MAX,
            max_updates: usize::MAX,
        }
    }

    #[must_use]
    pub const fn with_max_bins(mut self, count: usize) -> Self {
        self.max_bins = count;
        self
    }

    #[must_use]
    pub const fn with_max_updates(mut self, count: usize) -> Self {
        self.max_updates = count;
        self
    }
}

/// Exact counts by excitation-energy bin, with zero-point energies excluded.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StateCounts(Vec<BigUint>);

impl StateCounts {
    pub fn counts(&self) -> &[BigUint] {
        &self.0
    }

    /// Number of states in bins through and including `bin`. Out-of-grid
    /// queries are errors, never silently clamped to the last computed bin.
    pub fn sum_through(&self, bin: usize) -> Result<BigUint> {
        let range = self.0.get(..=bin).ok_or(VibrationalError::InvalidInput(
            "state-count bin outside grid",
        ))?;
        Ok(range.iter().sum())
    }
}

/// Beyer–Swinehart recursion on an exact common energy grid.
///
/// Each input quantum is a positive integer number of bins; repeated quanta
/// represent independent degenerate modes. No rounding of frequencies occurs.
pub fn beyer_swinehart(
    quanta: &[usize],
    max_bin: usize,
    limits: StateCountLimits,
) -> Result<StateCounts> {
    let size = max_bin
        .checked_add(1)
        .filter(|&n| n <= limits.max_bins)
        .ok_or(VibrationalError::Limit("state-count bins"))?;
    if quanta.contains(&0) {
        return Err(VibrationalError::InvalidInput(
            "positive grid quantum required",
        ));
    }
    let mut updates = WorkGuard::with_limit(Some(limits.max_updates));
    for &quantum in quanta {
        updates
            .charge(size.saturating_sub(quantum))
            .map_err(|err| VibrationalError::work(err, "state-count updates"))?;
    }
    let mut counts = Vec::new();
    counts
        .try_reserve_exact(size)
        .map_err(|_| VibrationalError::Limit("state-count allocation"))?;
    counts.resize_with(size, BigUint::zero);
    counts[0] = BigUint::one();
    for &quantum in quanta {
        for energy in quantum..size {
            check_cancelled()?;
            let (earlier, rest) = counts.split_at_mut(energy);
            rest[0] += &earlier[energy - quantum];
        }
    }
    Ok(StateCounts(counts))
}

/// RRKM on a common energy grid: `ρ(E)` is the reactant shell count divided
/// by the bin width; the TS count is cumulative starting at `threshold_bin`.
/// The threshold must include zero-point offsets if those are wanted.
pub fn rrkm_on_grid(
    reactant: &StateCounts,
    transition: &StateCounts,
    energy_bin: usize,
    threshold_bin: usize,
    bin_width: &Expr,
    planck: &Expr,
) -> Result<Expr> {
    let count = reactant
        .0
        .get(energy_bin)
        .ok_or(VibrationalError::InvalidInput("reactant bin outside grid"))?;
    if count.is_zero() {
        return Err(VibrationalError::InvalidInput(
            "RRKM undefined for an empty reactant shell",
        ));
    }
    let width = positive(bin_width, "positive RRKM energy bin width required")?;
    let sum = match energy_bin.checked_sub(threshold_bin) {
        Some(bin) => transition.sum_through(bin)?,
        None => BigUint::zero(),
    };
    rrkm_rate(
        &Expr::integer(sum),
        &Expr::integer(count.clone()).div(&width)?,
        planck,
    )
}
