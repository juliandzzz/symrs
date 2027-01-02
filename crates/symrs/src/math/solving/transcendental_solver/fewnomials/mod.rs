//! Certified real isolation on bounded boxes for sparse sums of products of
//! rational powers and exponentials of linear forms. All exclusions and
//! existence tests use outward-rounded intervals; a small residual alone
//! never certifies a root.

mod model;
mod rolle;
mod system;

pub use model::FewnomialTerm;
pub use rolle::khovanskii_rolle_bound;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs_algebra::ball::{Error, RealBall, Result};
use symrs_core::check_cancelled;

use model::Equation;
use system::{Step, System, covers, width};

/// Every zero in the requested domain is covered by one of these boxes.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
#[must_use]
pub struct FewnomialIsolation {
    /// Pairwise disjoint boxes, each proved to enclose exactly one root.
    /// Every coordinate has width at most the requested `delta`.
    pub certified: Vec<Vec<RealBall>>,
    /// Possible additional roots, not existence proofs. These may meet the
    /// certified boxes. A stalled arithmetic grid or structural deficiency
    /// may leave a box wider than `delta`.
    pub unresolved: Vec<Vec<RealBall>>,
}

impl FewnomialIsolation {
    /// The exact count of distinct real roots when no box remains undecided.
    #[must_use]
    pub fn root_count(&self) -> Option<usize> {
        self.unresolved.is_empty().then_some(self.certified.len())
    }
}

/// Isolate the zeros of `sum_i c_i x^a_i exp(b_i x)` on a closed interval.
/// Uses normalized derivative tests, IVT and interval Newton. A tangency or
/// an ambiguous sign at the supplied ball precision can remain unresolved.
///
/// # Errors
/// Same domain, dimension, `delta`, cancellation and arithmetic checks as
/// [`isolate_fewnomial_system`].
pub fn isolate_fewnomial_roots(
    terms: &[FewnomialTerm],
    interval: &RealBall,
    delta: &BigRational,
) -> Result<FewnomialIsolation> {
    let domain = std::slice::from_ref(interval);
    isolate(std::iter::once(terms), domain, delta)
}

/// Isolate all common real zeros of a square sparse system on a closed box.
/// The domain balls set the arithmetic precision. `delta` is an absolute
/// coordinate-width target, not a perturbation of the equations. No depth
/// or visit limit is imposed; cancellation aborts the entire computation.
///
/// # Errors
/// Requires a nonempty square system, conforming term vectors and positive
/// `delta`. Fractional powers require a strictly positive axis; negative
/// powers require an axis excluding zero, even in terms that cancel. Ball
/// arithmetic errors and cancellation propagate without partial counts.
pub fn isolate_fewnomial_system(
    equations: &[Vec<FewnomialTerm>],
    domain: &[RealBall],
    delta: &BigRational,
) -> Result<FewnomialIsolation> {
    isolate(equations.iter().map(Vec::as_slice), domain, delta)
}

fn isolate<'a>(
    rows: impl ExactSizeIterator<Item = &'a [FewnomialTerm]>,
    domain: &[RealBall],
    delta: &BigRational,
) -> Result<FewnomialIsolation> {
    check_cancelled()?;
    if rows.len() != domain.len() || domain.is_empty() {
        return Err(Error::DimensionMismatch);
    }
    if !delta.is_positive() {
        return Err(Error::Domain("delta must be positive"));
    }
    let equations = rows
        .map(|row| Equation::new(row, domain))
        .collect::<Result<_>>()?;
    let system = System::new(equations)?;
    let bits = domain
        .iter()
        .map(|x| x.precision().bits())
        .min()
        .expect("nonempty system");
    let grid = BigRational::new(BigInt::one(), BigInt::one() << bits);
    let mut pending = vec![domain.to_vec()];
    let mut roots: Vec<Root> = Vec::new();
    let mut unresolved = Vec::new();
    while let Some(cell) = pending.pop() {
        check_cancelled()?;
        if roots.iter().any(|root| covers(&root.proof, &cell)) {
            continue;
        }
        match system.contract(&cell, domain, delta)? {
            Step::Empty => {}
            Step::Deficient => unresolved.push(cell),
            Step::Unique { proof, enclosure } => {
                let root = Root { proof, enclosure };
                if roots.iter().any(|old| old.same_root(&root)) {
                    continue;
                }
                if roots.iter().any(|old| old.overlaps(&root)) {
                    // Mere overlap proves neither equality nor distinctness.
                    unresolved.push(root.enclosure);
                } else {
                    roots.push(root);
                }
            }
            Step::Open(candidate) => {
                let before = width(&cell);
                let after = width(&candidate);
                if !before.is_zero() && &after + &after <= before {
                    pending.push(candidate);
                } else if after <= *delta || (after <= grid && candidate == cell) {
                    unresolved.push(candidate);
                } else {
                    pending
                        .try_reserve(2)
                        .map_err(|_| Error::Limit("fewnomial subdivision"))?;
                    pending.extend(bisect(candidate)?);
                }
            }
        }
    }
    unresolved.retain(|cell| !roots.iter().any(|root| covers(&root.proof, cell)));
    let certified = roots.into_iter().map(|root| root.enclosure).collect();
    Ok(FewnomialIsolation {
        certified,
        unresolved,
    })
}

/// The proof box may be much wider than the reported enclosure. It is the
/// uniqueness region that permits safely deduplicating roots at shared cuts.
struct Root {
    proof: Vec<RealBall>,
    enclosure: Vec<RealBall>,
}

impl Root {
    fn same_root(&self, other: &Self) -> bool {
        covers(&self.proof, &other.enclosure) || covers(&other.proof, &self.enclosure)
    }

    fn overlaps(&self, other: &Self) -> bool {
        self.enclosure
            .iter()
            .zip(&other.enclosure)
            .all(|(x, y)| x.overlaps(y))
    }
}

fn bisect(mut right: Vec<RealBall>) -> Result<[Vec<RealBall>; 2]> {
    let (axis, x) = right
        .iter()
        .enumerate()
        .max_by_key(|(_, x)| x.radius())
        .expect("nonempty system");
    let mut left = right.clone();
    left[axis] = RealBall::from_bounds(x.lower(), x.midpoint().clone(), x.precision())?;
    right[axis] = RealBall::from_bounds(x.midpoint().clone(), x.upper(), x.precision())?;
    Ok([right, left])
}

#[cfg(test)]
mod tests;
