//! Exact finite matroids, stored as a bounded table of subset ranks.
//!
//! Ground-set labels are distinct `usize` values. Inputs may list labels in
//! any order; each returned subset is ordered by increasing label. Explicit
//! construction costs `2^n` rank entries for an `n`-element ground set.
//! [`TcsLimits`] caps enumeration and scalar work; the matrix constructors
//! and Tutte computation also account for their entry counts.

mod intersection;
mod polynomials;
mod presentation;
mod representation;

pub use intersection::{MatroidIntersectionCertificate, matroid_intersection};

use crate::{Result, TcsError, TcsLimits};

/// A finite matroid with a validated rank function on a fixed ground set.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Matroid {
    ground: Box<[usize]>,
    ranks: Box<[u8]>,
}

impl Matroid {
    /// Ground-set labels in increasing order.
    pub fn ground_set(&self) -> &[usize] {
        &self.ground
    }

    /// Rank of the whole ground set.
    pub fn full_rank(&self) -> usize {
        self.rank_of(self.full_mask())
    }

    /// Rank of a subset. Rejects repeated or unknown labels.
    pub fn rank(&self, subset: &[usize]) -> Result<usize> {
        Ok(self.rank_of(subset_mask(&self.ground, subset)?))
    }

    /// Tests independence. Rejects repeated or unknown labels.
    pub fn is_independent(&self, subset: &[usize]) -> Result<bool> {
        Ok(self.independent(subset_mask(&self.ground, subset)?))
    }

    /// Returns the subset and all elements whose addition does not raise its rank.
    pub fn closure(&self, subset: &[usize]) -> Result<Vec<usize>> {
        let mask = subset_mask(&self.ground, subset)?;
        let rank = self.rank_of(mask);
        let mut closure = mask;
        for bit in bits(self.full_mask() ^ mask) {
            if self.rank_of(mask | bit) == rank {
                closure |= bit;
            }
        }
        Ok(labels(&self.ground, closure).collect())
    }

    /// Enumerates the closed subsets (flats).
    pub fn flats(&self, limits: TcsLimits) -> Result<Vec<Vec<usize>>> {
        self.enumerate(limits, |mask| {
            let rank = self.rank_of(mask);
            bits(self.full_mask() ^ mask).all(|bit| self.rank_of(mask | bit) != rank)
        })
    }

    /// Enumerates the minimal dependent subsets (circuits).
    pub fn circuits(&self, limits: TcsLimits) -> Result<Vec<Vec<usize>>> {
        self.enumerate(limits, |mask| self.circuit(mask))
    }

    /// Enumerates the maximal independent subsets (bases).
    pub fn bases(&self, limits: TcsLimits) -> Result<Vec<Vec<usize>>> {
        let rank = self.full_rank();
        self.enumerate(limits, |mask| {
            cardinality(mask) == rank && self.independent(mask)
        })
    }

    /// Returns the matroid whose bases are the complements of the original bases.
    pub fn dual(&self, limits: TcsLimits) -> Result<Self> {
        require_enumeration(limits, self.ranks.len(), 1)?;
        let full = self.full_mask();
        let rank = self.full_rank();
        let ranks = (0..=full)
            .map(|mask| (cardinality(mask) + self.rank_of(full ^ mask) - rank) as u8)
            .collect();
        Ok(Self {
            ground: self.ground.clone(),
            ranks,
        })
    }

    /// Deletes the specified elements and preserves the labels of the others.
    pub fn delete(&self, subset: &[usize], limits: TcsLimits) -> Result<Self> {
        self.build_minor(subset_mask(&self.ground, subset)?, 0, limits)
    }

    /// Contracts the specified elements and preserves the labels of the others.
    pub fn contract(&self, subset: &[usize], limits: TcsLimits) -> Result<Self> {
        let mask = subset_mask(&self.ground, subset)?;
        self.build_minor(mask, mask, limits)
    }

    /// Returns the connectivity function `r(A) + r(E \ A) - r(E)`.
    pub fn connectivity(&self, subset: &[usize]) -> Result<usize> {
        let mask = subset_mask(&self.ground, subset)?;
        Ok(self.rank_of(mask) + self.rank_of(self.full_mask() ^ mask) - self.full_rank())
    }

    /// Returns the ground sets of the connected components (direct-sum factors).
    pub fn components(&self, limits: TcsLimits) -> Result<Vec<Vec<usize>>> {
        let width = self.ground.len() + 1;
        limits.require_states(self.ground.len())?;
        limits.require_work(width * width)?;
        let full = self.full_mask();
        let basis = bits(full).fold(0, |basis, bit| {
            let candidate = basis | bit;
            if self.independent(candidate) {
                candidate
            } else {
                basis
            }
        });
        let mut adjacency = vec![0; self.ground.len()];
        // Fundamental circuits suffice to recover every connected component.
        for outside in bits(full ^ basis) {
            for inside in bits(basis) {
                if self.independent((basis ^ inside) | outside) {
                    adjacency[position(inside)] |= outside;
                    adjacency[position(outside)] |= inside;
                }
            }
        }
        let mut unvisited = full;
        let mut components = Vec::new();
        while let Some(seed) = bits(unvisited).next() {
            let mut component = seed;
            let mut queue = seed;
            unvisited ^= seed;
            while let Some(bit) = bits(queue).next() {
                let neighbors = adjacency[position(bit)] & unvisited;
                queue = (queue ^ bit) | neighbors;
                unvisited ^= neighbors;
                component |= neighbors;
            }
            components.push(labels(&self.ground, component).collect());
        }
        Ok(components)
    }

    /// Tests connectedness (the empty matroid has no connected component).
    pub fn is_connected(&self, limits: TcsLimits) -> Result<bool> {
        Ok(self.components(limits)?.len() == 1)
    }

    fn build_minor(&self, removed: usize, contracted: usize, limits: TcsLimits) -> Result<Self> {
        let retained = self.full_mask() ^ removed;
        let states = 1 << cardinality(retained);
        require_enumeration(limits, states, 1)?;
        let offset = self.ranks[contracted];
        let mut parent_mask: usize = 0;
        let ranks = (0..states)
            .map(|_| {
                let rank = self.ranks[parent_mask | contracted] - offset;
                // Increment the packed subset directly in the retained bit positions.
                parent_mask = parent_mask.wrapping_sub(retained) & retained;
                rank
            })
            .collect();
        Ok(Self {
            ground: labels(&self.ground, retained).collect(),
            ranks,
        })
    }

    fn enumerate(
        &self,
        limits: TcsLimits,
        predicate: impl Fn(usize) -> bool,
    ) -> Result<Vec<Vec<usize>>> {
        require_enumeration(limits, self.ranks.len(), self.ground.len() + 1)?;
        Ok((0..self.ranks.len())
            .filter(|&mask| predicate(mask))
            .map(|mask| labels(&self.ground, mask).collect())
            .collect())
    }

    fn full_mask(&self) -> usize {
        self.ranks.len() - 1
    }

    fn rank_of(&self, mask: usize) -> usize {
        usize::from(self.ranks[mask])
    }

    fn independent(&self, mask: usize) -> bool {
        self.rank_of(mask) == cardinality(mask)
    }

    fn circuit(&self, mask: usize) -> bool {
        !self.independent(mask) && bits(mask).all(|bit| self.independent(mask ^ bit))
    }
}

fn ground_set(ground: &[usize]) -> Result<(Box<[usize]>, usize)> {
    let states = table_states(ground.len())?;
    let mut ground: Box<[usize]> = Box::from(ground);
    ground.sort_unstable();
    if ground.windows(2).any(|pair| pair[0] == pair[1]) {
        return Err(TcsError::InvalidInput("repeated matroid ground-set label"));
    }
    Ok((ground, states))
}

fn table_states(width: usize) -> Result<usize> {
    u32::try_from(width)
        .ok()
        .and_then(|width| 1_usize.checked_shl(width))
        .filter(|&states| states <= isize::MAX as usize)
        .ok_or(TcsError::LimitExceeded("matroid rank table"))
}

fn subset_mask(ground: &[usize], subset: &[usize]) -> Result<usize> {
    if subset.len() > ground.len() {
        return Err(TcsError::InvalidInput(
            "subset is larger than the ground set",
        ));
    }
    subset.iter().try_fold(0, |mask, label| {
        let index = ground
            .binary_search(label)
            .map_err(|_| TcsError::InvalidInput("unknown matroid ground-set label"))?;
        let bit = 1 << index;
        if mask & bit != 0 {
            return Err(TcsError::InvalidInput("repeated matroid subset label"));
        }
        Ok(mask | bit)
    })
}

fn labels(ground: &[usize], mask: usize) -> impl Iterator<Item = usize> + '_ {
    bits(mask).map(|bit| ground[position(bit)])
}

fn bits(mut mask: usize) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        if mask == 0 {
            return None;
        }
        let bit = 1 << mask.trailing_zeros();
        mask ^= bit;
        Some(bit)
    })
}

fn position(bit: usize) -> usize {
    bit.trailing_zeros() as usize
}

fn cardinality(mask: usize) -> usize {
    mask.count_ones() as usize
}

fn require_enumeration(
    limits: TcsLimits,
    states: usize,
    operations_per_state: usize,
) -> Result<()> {
    limits.require_states(states)?;
    let work = states
        .checked_mul(operations_per_state)
        .ok_or(TcsError::LimitExceeded("matroid enumeration work"))?;
    limits.require_work(work)
}

#[cfg(test)]
mod tests;
