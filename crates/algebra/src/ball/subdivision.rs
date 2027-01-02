//! Certified branch-and-bound on closed boxes with exact rational cuts.
//! Only a complete cover can prove a universal property. A witness, in
//! contrast, can conclude an existential search even after a stalled box.

use std::collections::VecDeque;

use num_rational::BigRational;
use num_traits::Zero;
use symrs_core::check_cancelled;

use super::{Error, RealBall, Result, interval_newton_step};

/// Limits apply to visited boxes and to bisections along each path.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SubdivisionLimits {
    max_boxes: usize,
    max_depth: usize,
}

impl Default for SubdivisionLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

impl SubdivisionLimits {
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_boxes: usize::MAX,
            max_depth: usize::MAX,
        }
    }

    #[must_use]
    pub const fn with_max_boxes(mut self, count: usize) -> Self {
        self.max_boxes = count;
        self
    }

    #[must_use]
    pub const fn with_max_depth(mut self, depth: usize) -> Self {
        self.max_depth = depth;
        self
    }
}

/// Classification supplied by the problem-specific enclosure proof.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Branch<W> {
    /// The entire part of this box in the domain is certified.
    Accept,
    /// A decisive result (for example a certified counterexample).
    Witness(W),
    /// Bounds are inconclusive; bisect and try both halves.
    Split,
}

/// Incomplete searches never return a partial cover as a certificate.
#[derive(Clone, Debug, Eq, PartialEq)]
#[must_use]
pub enum Outcome<W> {
    Covered {
        leaves: usize,
    },
    Witness(W),
    BoxLimit,
    /// First unsplittable box: either a singleton or at the depth limit.
    Unresolved(Vec<RealBall>),
}

/// Visits boxes breadth first. The largest fraction of an original axis
/// is split first (last axis wins ties), so units do not starve small axes.
/// Callers prove each accepted box and any witness; if undecidable at the
/// working precision, supply a finite budget or a cancellation token.
///
/// # Errors
/// Propagates cancellation, allocation failure and classifier errors.
pub fn subdivide<W>(
    domain: Vec<RealBall>,
    limits: SubdivisionLimits,
    classify: impl FnMut(&[RealBall]) -> Result<Branch<W>>,
) -> Result<Outcome<W>> {
    subdivide_where(domain, limits, |_| true, classify)
}

/// Like [`subdivide`], ignoring boxes proven disjoint from a constrained
/// domain. `intersects` must only return false when the intersection is empty.
/// Disjoint boxes consume no visits and contribute no leaves.
///
/// # Errors
/// Propagates cancellation, allocation failure and classifier errors.
pub fn subdivide_where<W>(
    domain: Vec<RealBall>,
    limits: SubdivisionLimits,
    intersects: impl Fn(&[RealBall]) -> bool,
    mut classify: impl FnMut(&[RealBall]) -> Result<Branch<W>>,
) -> Result<Outcome<W>> {
    check_cancelled()?;
    let radii: Vec<_> = domain.iter().map(|x| x.radius().clone()).collect();
    let mut pending = VecDeque::from([(domain, 0usize)]);
    let mut remaining = limits.max_boxes;
    let mut leaves = 0usize;
    let mut unresolved = None;
    while let Some((cell, depth)) = pending.pop_front() {
        check_cancelled()?;
        if !intersects(&cell) {
            continue;
        }
        let Some(next) = remaining.checked_sub(1) else {
            return Ok(Outcome::BoxLimit);
        };
        remaining = next;
        match classify(&cell)? {
            Branch::Witness(w) => return Ok(Outcome::Witness(w)),
            Branch::Accept => {
                leaves = leaves
                    .checked_add(1)
                    .ok_or(Error::Limit("subdivision leaves"))?;
            }
            Branch::Split => {
                if depth == limits.max_depth || cell.iter().all(|x| x.radius().is_zero()) {
                    unresolved.get_or_insert(cell);
                    continue;
                }
                let next_depth = depth
                    .checked_add(1)
                    .ok_or(Error::Limit("subdivision depth"))?;
                pending
                    .try_reserve(2)
                    .map_err(|_| Error::Limit("subdivision queue"))?;
                pending.extend(bisect(cell, &radii).map(|child| (child, next_depth)));
            }
        }
    }
    Ok(unresolved.map_or(Outcome::Covered { leaves }, Outcome::Unresolved))
}

fn bisect(mut right: Vec<RealBall>, radii: &[BigRational]) -> [Vec<RealBall>; 2] {
    let (_, axis) = right
        .iter()
        .zip(radii)
        .enumerate()
        .filter(|(_, (x, _))| !x.radius().is_zero())
        .map(|(i, (x, original))| (x.radius() / original, i))
        .max()
        .expect("a non-singleton has a positive radius");
    let mut left = right.clone();
    let x = &right[axis];
    left[axis] = RealBall::ordered_bounds(x.lower(), x.midpoint().clone(), x.precision());
    right[axis] = RealBall::ordered_bounds(x.midpoint().clone(), x.upper(), x.precision());
    [left, right]
}

/// Returns the index of a strict minimum proved by separation from every
/// other enclosure. Touching bounds are inconclusive, as is an empty set.
///
/// # Errors
/// Returns an error on cancellation.
pub fn strict_minimum(values: &[RealBall]) -> Result<Option<usize>> {
    let mut best = None;
    for (index, value) in values.iter().enumerate() {
        check_cancelled()?;
        let hi = value.upper();
        if best.as_ref().is_none_or(|(_, bound)| hi < *bound) {
            best = Some((index, hi));
        }
    }
    let Some((index, hi)) = best else {
        return Ok(None);
    };
    for (i, value) in values.iter().enumerate() {
        check_cancelled()?;
        if i != index && hi >= value.lower() {
            return Ok(None);
        }
    }
    Ok(Some(index))
}

/// Certifies a unique increasing crossing by endpoint signs and a positive
/// derivative enclosure, then intersects the bracket with its Newton image.
/// `value` and `derivative` must enclose the same C¹ function and its
/// derivative. Returns `None` when the test is inconclusive.
///
/// # Errors
/// Propagates cancellation and errors from the value enclosures.
pub fn increasing_crossing(
    region: &RealBall,
    derivative: &RealBall,
    mut value: impl FnMut(&RealBall) -> Result<RealBall>,
) -> Result<Option<(RealBall, [RealBall; 2])>> {
    check_cancelled()?;
    if !derivative.is_strictly_positive() {
        return Ok(None);
    }
    let point = |x: &BigRational| RealBall::from_rational(x, region.precision());
    let endpoints = [
        value(&point(&region.lower()))?,
        value(&point(&region.upper()))?,
    ];
    if !endpoints[0].is_strictly_negative() || !endpoints[1].is_strictly_positive() {
        return Ok(None);
    }
    let image = interval_newton_step(region, &value(&point(region.midpoint()))?, derivative)?;
    Ok(image.intersect(region).map(|root| (root, endpoints)))
}
