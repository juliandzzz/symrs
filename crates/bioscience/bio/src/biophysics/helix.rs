//! Exact finite-chain partition sums and normalized occupation.

use symrs::{Expr, ExprError};

use super::ratio;

/// A partition sum and its first unnormalized bound-site moment.
#[derive(Clone, Debug)]
pub struct HelixPartition {
    length: usize,
    moments: Moments,
}

impl HelixPartition {
    /// The sum of the configuration weights.
    #[must_use]
    pub fn partition_sum(&self) -> &Expr {
        &self.moments.weight
    }

    /// The sum of each configuration weight times its number of bound sites.
    #[must_use]
    pub fn weighted_bound_sites(&self) -> &Expr {
        &self.moments.sites
    }

    /// The mean bound-site fraction, or `None` for the empty chain.
    ///
    /// # Errors
    /// Returns an expression error when the nonempty chain has zero partition sum.
    pub fn helicity(&self) -> Result<Option<Expr>, ExprError> {
        if self.length == 0 {
            return Ok(None);
        }
        ratio(
            self.moments.sites.clone(),
            Expr::integer(self.length) * &self.moments.weight,
        )
        .map(Some)
    }
}

/// Open Zimm–Bragg chain: each helical run of length `k` has weight
/// `initiation * propagation^k`; coil sites have unit weight.
/// The chain begins with a virtual coil and has no terminal field.
#[must_use]
pub fn zimm_bragg(length: usize, initiation: &Expr, propagation: &Expr) -> HelixPartition {
    let start_weight = initiation * propagation;
    let mut coil = Moments::unit();
    let mut helix = Moments::zero();
    for _ in 0..length {
        (coil, helix) = (
            coil.plus(&helix),
            coil.extend(&start_weight).plus(&helix.extend(propagation)),
        );
    }
    HelixPartition {
        length,
        moments: coil.plus(&helix),
    }
}

/// Boundary conditions of a Poland–Scheraga chain.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PolandScheragaEnds {
    /// The all-unbound chain and unbound end tails have unit weight.
    Free,
    /// Nonempty chains must bind both end sites.
    Bound,
}

/// Finite Poland–Scheraga renewal sum. A bound site contributes `bound_weight`;
/// an internal loop of `g >= 1` unbound sites contributes `loop_weight(g)`.
/// Consecutive bound sites have no loop factor. A power law can be supplied as
/// the loop weight; absent sequence data, all sites share the same bound weight.
/// The empty chain has unit weight under either boundary convention.
#[must_use]
pub fn poland_scheraga(
    length: usize,
    bound_weight: &Expr,
    ends: PolandScheragaEnds,
    mut loop_weight: impl FnMut(usize) -> Expr,
) -> HelixPartition {
    let loops: Vec<_> = (1..length.saturating_sub(1))
        .map(&mut loop_weight)
        .collect();
    let mut ending = Vec::<Moments>::with_capacity(length);
    let mut free_sum = Moments::unit();
    for i in 0..length {
        let mut prefix = if i == 0 || ends == PolandScheragaEnds::Free {
            Moments::unit()
        } else {
            Moments::zero()
        };
        if let Some((adjacent, separated)) = ending.split_last() {
            prefix = prefix.plus(adjacent);
            for (earlier, loop_weight) in separated.iter().rev().zip(&loops) {
                prefix = prefix.plus(&earlier.scale(loop_weight));
            }
        }
        let bound = prefix.extend(bound_weight);
        if ends == PolandScheragaEnds::Free {
            free_sum = free_sum.plus(&bound);
        }
        ending.push(bound);
    }
    let moments = match ends {
        PolandScheragaEnds::Free => free_sum,
        PolandScheragaEnds::Bound => ending.pop().unwrap_or_else(Moments::unit),
    };
    HelixPartition { length, moments }
}

#[derive(Clone, Debug)]
struct Moments {
    weight: Expr,
    sites: Expr,
}

impl Moments {
    fn unit() -> Self {
        Self {
            weight: Expr::integer(1),
            sites: Expr::integer(0),
        }
    }

    fn zero() -> Self {
        Self {
            weight: Expr::integer(0),
            sites: Expr::integer(0),
        }
    }

    fn plus(&self, rhs: &Self) -> Self {
        Self {
            weight: &self.weight + &rhs.weight,
            sites: &self.sites + &rhs.sites,
        }
    }

    fn scale(&self, weight: &Expr) -> Self {
        Self {
            weight: &self.weight * weight,
            sites: &self.sites * weight,
        }
    }

    fn extend(&self, site_weight: &Expr) -> Self {
        let mut extended = self.scale(site_weight);
        extended.sites += &extended.weight;
        extended
    }
}
