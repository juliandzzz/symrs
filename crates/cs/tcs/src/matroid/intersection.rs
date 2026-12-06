//! Edmonds’ augmenting-path algorithm and independent rank-partition verification.

use std::collections::VecDeque;

use super::{Matroid, bits, cardinality, labels, position, subset_mask};
use crate::{Result, TcsError, TcsLimits};

/// The primal and dual witnesses for maximum-cardinality matroid intersection.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MatroidIntersectionCertificate {
    /// A subset `I` independent in both matroids.
    pub common_independent_set: Vec<usize>,
    /// The side `A` of the partition with `|I| = r_first(A) + r_second(E \ A)`.
    pub rank_partition: Vec<usize>,
}

impl MatroidIntersectionCertificate {
    /// Checks feasibility and the rank bound directly, without running intersection.
    /// Malformed witness data yields `Ok(false)`. Different input grounds are an error.
    pub fn verify(&self, first: &Matroid, second: &Matroid) -> Result<bool> {
        common_ground(first, second)?;
        let (Ok(independent), Ok(partition)) = (
            subset_mask(first.ground_set(), &self.common_independent_set),
            subset_mask(first.ground_set(), &self.rank_partition),
        ) else {
            return Ok(false);
        };
        Ok(first.independent(independent)
            && second.independent(independent)
            && cardinality(independent)
                == first.rank_of(partition) + second.rank_of(first.full_mask() ^ partition))
    }
}

/// Computes a maximum common independent set and a matching rank-partition bound.
/// The two matroids must have the same ground-set labels.
pub fn matroid_intersection(
    first: &Matroid,
    second: &Matroid,
    limits: TcsLimits,
) -> Result<MatroidIntersectionCertificate> {
    common_ground(first, second)?;
    let n = first.ground_set().len();
    limits.require_states(n)?;
    // At most n augmentations and one final search, each over at most n² arcs.
    limits.require_work((n + 1).pow(3))?;
    let mut independent = 0;
    loop {
        match search(first, second, independent) {
            Search::Path(path) => independent ^= path,
            Search::Unreachable(partition) => {
                return Ok(MatroidIntersectionCertificate {
                    common_independent_set: labels(first.ground_set(), independent).collect(),
                    rank_partition: labels(first.ground_set(), partition).collect(),
                });
            }
        }
    }
}

fn common_ground(first: &Matroid, second: &Matroid) -> Result<()> {
    if first.ground_set() != second.ground_set() {
        return Err(TcsError::InvalidInput(
            "matroid intersection requires equal ground sets",
        ));
    }
    Ok(())
}

enum Search {
    Path(usize),
    Unreachable(usize),
}

fn search(first: &Matroid, second: &Matroid, independent: usize) -> Search {
    let full = first.full_mask();
    let outside = full ^ independent;
    let mut unreached = full;
    let mut queue = VecDeque::with_capacity(first.ground_set().len());
    let mut previous = vec![0; first.ground_set().len()];
    for root in bits(outside).filter(|&bit| first.independent(independent | bit)) {
        unreached ^= root;
        queue.push_back(root);
    }

    while let Some(from) = queue.pop_front() {
        let (matroid, candidates) = if from & independent != 0 {
            (first, outside)
        } else {
            if second.independent(independent | from) {
                return Search::Path(path_mask(&previous, from));
            }
            (second, independent)
        };
        for to in bits(candidates & unreached) {
            if matroid.independent(independent ^ from ^ to) {
                unreached ^= to;
                previous[position(to)] = from;
                queue.push_back(to);
            }
        }
    }
    // Every reachable outside element is spanned by reachable I in the second
    // matroid, and every unreachable outside element by unreachable I in the first.
    Search::Unreachable(unreached)
}

fn path_mask(previous: &[usize], mut from: usize) -> usize {
    let mut path = 0;
    while from != 0 {
        path |= from;
        from = previous[position(from)];
    }
    path
}
