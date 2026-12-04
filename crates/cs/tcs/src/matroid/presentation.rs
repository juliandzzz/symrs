//! Certified construction from finite set-family or rank presentations.

use super::{Matroid, bits, cardinality, ground_set, labels, require_enumeration, subset_mask};
use crate::{Result, TcsError, TcsLimits};

impl Matroid {
    /// Constructs from the complete family of bases; rejects invalid or duplicate bases.
    pub fn from_bases(ground: &[usize], bases: &[Vec<usize>], limits: TcsLimits) -> Result<Self> {
        Self::from_family(ground, bases, Family::Bases, limits)
    }

    /// Constructs from all independent sets, including the empty set.
    pub fn from_independent_sets(
        ground: &[usize],
        independent: &[Vec<usize>],
        limits: TcsLimits,
    ) -> Result<Self> {
        Self::from_family(ground, independent, Family::Independent, limits)
    }

    /// Constructs from all circuits. An empty family describes a free matroid.
    pub fn from_circuits(
        ground: &[usize],
        circuits: &[Vec<usize>],
        limits: TcsLimits,
    ) -> Result<Self> {
        Self::from_family(ground, circuits, Family::Circuits, limits)
    }

    /// Samples `rank` in subset-mask order over the sorted labels.
    /// Rejects any sampled rank table that violates the matroid rank axioms.
    pub fn from_rank_oracle(
        ground: &[usize],
        mut rank: impl FnMut(&[usize]) -> usize,
        limits: TcsLimits,
    ) -> Result<Self> {
        let (ground, states) = ground_set(ground)?;
        require_enumeration(limits, states, validation_work(ground.len()) + ground.len())?;
        let mut subset = Vec::with_capacity(ground.len());
        let mut ranks = Vec::with_capacity(states);
        for mask in 0..states {
            subset.clear();
            subset.extend(labels(&ground, mask));
            let rank = rank(&subset);
            if rank > subset.len() {
                return Err(TcsError::InvalidInput(
                    "matroid rank exceeds subset cardinality",
                ));
            }
            ranks.push(rank as u8);
        }
        validate_ranks(&ranks)?;
        Ok(Self {
            ground,
            ranks: ranks.into_boxed_slice(),
        })
    }

    fn from_family(
        ground: &[usize],
        sets: &[Vec<usize>],
        kind: Family,
        limits: TcsLimits,
    ) -> Result<Self> {
        let (ground, states) = ground_set(ground)?;
        limits.require_states(states)?;
        limits.require_states(sets.len())?;
        let n = ground.len();
        let lookup = n.checked_ilog2().map_or(0, |log| log as usize + 1);
        let transforms = if matches!(kind, Family::Independent) {
            1
        } else {
            2
        };
        let width = validation_work(n) + transforms * n + n + 4;
        let work = sets
            .len()
            .checked_mul(n * lookup + 1)
            .and_then(|parse| parse.checked_add(states.checked_mul(width)?))
            .ok_or(TcsError::LimitExceeded("matroid family work"))?;
        limits.require_work(work)?;

        let mut supplied = vec![false; states];
        for subset in sets {
            let mask = subset_mask(&ground, subset)?;
            if std::mem::replace(&mut supplied[mask], true) {
                return Err(TcsError::InvalidInput(
                    "duplicate subset in the matroid family",
                ));
            }
        }
        let ranks = family_ranks(&supplied, kind);
        validate_ranks(&ranks)?;
        let matroid = Self { ground, ranks };
        for (mask, &listed) in supplied.iter().enumerate() {
            let matches = match kind {
                Family::Bases => {
                    matroid.independent(mask) && cardinality(mask) == matroid.full_rank()
                }
                Family::Independent => matroid.independent(mask),
                Family::Circuits => matroid.circuit(mask),
            };
            if listed != matches {
                return Err(TcsError::InvalidInput(
                    "matroid set family does not match the derived ranks",
                ));
            }
        }
        Ok(matroid)
    }
}

#[derive(Clone, Copy)]
enum Family {
    Bases,
    Independent,
    Circuits,
}

fn family_ranks(supplied: &[bool], kind: Family) -> Box<[u8]> {
    let states = supplied.len();
    let mut candidates = supplied.to_vec();
    match kind {
        Family::Bases => {
            for bit in bits(states - 1) {
                for mask in (0..states).filter(|mask| mask & bit == 0) {
                    candidates[mask] |= candidates[mask | bit];
                }
            }
        }
        Family::Independent => {}
        Family::Circuits => {
            for bit in bits(states - 1) {
                for mask in (0..states).filter(|mask| mask & bit != 0) {
                    candidates[mask] |= candidates[mask ^ bit];
                }
            }
            for candidate in &mut candidates {
                *candidate = !*candidate;
            }
        }
    }
    let mut ranks: Box<[u8]> = candidates
        .into_iter()
        .enumerate()
        .map(|(mask, independent)| {
            if independent {
                cardinality(mask) as u8
            } else {
                0
            }
        })
        .collect();
    for bit in bits(states - 1) {
        for mask in (0..states).filter(|mask| mask & bit != 0) {
            ranks[mask] = ranks[mask].max(ranks[mask ^ bit]);
        }
    }
    ranks
}

fn validate_ranks(ranks: &[u8]) -> Result<()> {
    // The rank at ∅ is already zero: every sampled or derived rank is at most |S|.
    // Edge and square inequalities on the Boolean lattice imply the global axioms.
    for (mask, &rank) in ranks.iter().enumerate() {
        for a in bits(mask) {
            let previous = ranks[mask ^ a];
            if rank < previous || rank > previous + 1 {
                return Err(TcsError::InvalidInput(
                    "matroid rank violates monotonicity or the unit increment bound",
                ));
            }
            for b in bits(mask & (a - 1)) {
                if rank + ranks[mask ^ a ^ b] > previous + ranks[mask ^ b] {
                    return Err(TcsError::InvalidInput("matroid rank is not submodular"));
                }
            }
        }
    }
    Ok(())
}

fn validation_work(width: usize) -> usize {
    1 + width + width * width.saturating_sub(1) / 2
}
