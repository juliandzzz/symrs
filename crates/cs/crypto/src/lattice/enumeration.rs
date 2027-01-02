//! Exact, budgeted Schnorr–Euchner sphere enumeration.

use std::{num::NonZeroUsize, ops::Range};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};

use super::GramSchmidt;
use super::gso::{Projection, nearest_integer};

/// Shared by complete SVP/CVP queries, proof replay, and projected BKZ block searches.
pub(super) struct SphereSearch {
    remaining: usize,
}

pub(super) struct Exhausted;

/// The projected objective on the searched block. The perpendicular residual is constant.
pub(super) enum Objective<'a> {
    NonzeroShortest,
    Closest(&'a [BigRational]),
}

impl SphereSearch {
    pub(super) fn new(max_nodes: NonZeroUsize) -> Self {
        Self {
            remaining: max_nodes.get(),
        }
    }

    /// Finds a minimum-norm nonzero projected combination strictly shorter than the first row.
    /// If there is none, the first row itself certifiably attains the minimum.
    pub(super) fn find_shorter(
        &mut self,
        gso: &GramSchmidt,
        block: Range<usize>,
    ) -> Result<Option<Vec<BigInt>>, Exhausted> {
        let bound = gso.projected_contribution(block.start, &BigRational::one());
        self.search(gso, block, Objective::NonzeroShortest, bound)
    }

    /// Searches only the open ball at the incumbent bound. A finished search proves no
    /// admissible point has strictly smaller norm than the returned minimum (or the incumbent).
    pub(super) fn search(
        &mut self,
        gso: &GramSchmidt,
        block: Range<usize>,
        objective: Objective<'_>,
        mut bound: BigRational,
    ) -> Result<Option<Vec<BigInt>>, Exhausted> {
        if bound.is_zero() {
            return Ok(None);
        }
        let mut best = None;
        let mut coefficients = vec![BigInt::zero(); block.len()];
        let mut levels = vec![SearchLevel::new(
            objective.center(block.end - 1),
            BigRational::zero(),
        )];
        while let Some(depth) = levels.len().checked_sub(1) {
            let index = block.len() - 1 - depth;
            let level = block.start + index;
            let frame = &mut levels[depth];
            self.remaining = self.remaining.checked_sub(1).ok_or(Exhausted)?;
            let candidate = frame.next_candidate();
            let offset = BigRational::from_integer(candidate.clone()) - &frame.center;
            let norm = &frame.suffix_norm + gso.projected_contribution(level, &offset);
            if norm >= bound {
                // Siblings are ordered by distance to this center, so none can improve it.
                levels.pop();
                continue;
            }

            coefficients[index] = candidate;
            if index != 0 {
                let center = objective.center(level - 1)
                    - gso.higher_row_contribution(level - 1, &coefficients[index..]);
                levels.push(SearchLevel::new(center, norm));
            } else if objective.admits(&norm) {
                if norm.is_zero() {
                    return Ok(Some(coefficients));
                }
                bound = norm;
                best = Some(coefficients.clone());
            }
        }
        Ok(best)
    }
}

impl Objective<'_> {
    fn center(&self, level: usize) -> BigRational {
        match self {
            Self::NonzeroShortest => BigRational::zero(),
            Self::Closest(target) => target[level].clone(),
        }
    }

    fn admits(&self, norm: &BigRational) -> bool {
        !norm.is_zero() || matches!(self, Self::Closest(_))
    }
}

struct SearchLevel {
    center: BigRational,
    suffix_norm: BigRational,
    candidate: BigInt,
    step: BigInt,
}

impl SearchLevel {
    fn new(center: BigRational, suffix_norm: BigRational) -> Self {
        let candidate = nearest_integer(&center);
        let step = if BigRational::from_integer(candidate.clone()) <= center {
            BigInt::one()
        } else {
            -BigInt::one()
        };
        Self {
            center,
            suffix_norm,
            candidate,
            step,
        }
    }

    fn next_candidate(&mut self) -> BigInt {
        let next = &self.candidate + &self.step;
        let direction: i32 = if self.step.is_positive() { -1 } else { 1 };
        self.step = -&self.step + direction;
        std::mem::replace(&mut self.candidate, next)
    }
}
