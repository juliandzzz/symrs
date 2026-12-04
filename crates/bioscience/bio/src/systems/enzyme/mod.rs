//! Exact King–Altman laws for conserved finite enzyme-state mechanisms.
//!
//! # Mechanism examples
//!
//! Model each directed arrow as a [`Transition`]; write reversible binding as
//! two arrows. Keep turnover as a separate arrow even when it shares both state
//! endpoints with dissociation. Pass signed yields in the same order as the
//! transitions, giving pure binding yield zero.
//!
//! **Michaelis–Menten.** In states `E`, `ES`, use binding `E → ES` at
//! `u = k_on*S`, dissociation `ES → E` at `b = k_off`, and turnover `ES → E`
//! at `k = k_cat` with unit yield. The result is `Et*k*u/(b + k + u)`.
//!
//! ```
//! use symrs::Expr;
//! use symrs_bio::systems::enzyme::{KingAltman, Transition};
//!
//! let mechanism = [
//!     Transition::new(0, 1, Expr::integer(2)), // binding
//!     Transition::new(1, 0, Expr::integer(3)), // dissociation
//!     Transition::new(1, 0, Expr::integer(2)), // turnover
//! ];
//! let steady = KingAltman::derive(2, &mechanism, 100)?;
//! let rate = steady.rate_law(Expr::integer(21), &[0, 0, 1])?;
//! assert_eq!(rate, Expr::integer(12));
//! # Ok::<(), symrs_bio::systems::enzyme::KingAltmanError>(())
//! ```
//!
//! **Competitive, uncompetitive, and mixed inhibition.** To the preceding
//! mechanism add the inactive binding pair `E ↔ EI` at forward/backward rates
//! `(w, c)` for competitive inhibition, or `ES ↔ ESI` at `(x, y)` for
//! uncompetitive inhibition. Add both for mixed inhibition. With positive off
//! rates, put `r = u/(b+k)` and use `Et*k*r/(1 + w/c + r*(1+x/y))`, omitting
//! the ratio for each absent binding pair. This reduction assumes no additional
//! routes or turnover from the inhibited states; the graph law itself does not.
//!
//! **Concerted Hill model.** If the only occupancies are empty `E` and fully
//! occupied `ES_n`, use an all-or-none binding arrow `E → ES_n` at `a*S^n`
//! with integer `n ≥ 1`, and keep the off and turnover arrows as above. The
//! exact law for this two-state model when `a > 0` is `Et*k*S^n/(K + S^n)`, where
//! `K = (b+k)/a`. This is not a reduction of arbitrary allosteric mechanisms:
//! include partially occupied conformations as states when they are present.
//!
//! **Ordered sequential Bi–Bi.** Use `E ↔ EA ↔ EAB` with binding pairs
//! `(u, b)` and `(v, d)`, where `u` and `v` include the respective substrate
//! concentrations. Add `EAB → E` at `k` with unit yield for each product:
//! `Et*k*u*v/((b+u)*(d+k) + v*(k+u))`. The final step lumps product release;
//! use separate product-bound states if release is resolved.
//!
//! **Ping–pong Bi–Bi.** Begin with `E ↔ EA` at `(u, b)`, then add `EA → F`
//! at `k` with first-product yield one, `F ↔ FB` at `(v, d)`, and `FB → E`
//! at `h` with second-product yield one. The two steady fluxes coincide and
//! each is `Et*u*v*k*h/((b+k)*v*h + (d+h)*u*k + u*v*(h+k))`.

use symrs::{Expr, ExprError};
use thiserror::Error;

use crate::ScalarDomain;

/// One directed transition. Rates are pseudo-first-order in the enzyme state;
/// fixed ligand concentrations and any symbolic dependence belong in `rate`.
#[derive(Clone, Debug)]
pub struct Transition {
    from: usize,
    to: usize,
    rate: Expr,
}

impl Transition {
    pub fn new(from: usize, to: usize, rate: Expr) -> Self {
        Self { from, to, rate }
    }
}

/// King–Altman rooted-tree weights and their common normalizer.
#[derive(Clone, Debug)]
pub struct KingAltman {
    weights: Vec<Expr>,
    inverse_normalizer: Expr,
    transition_weights: Vec<Expr>,
}

#[derive(Debug, Error)]
pub enum KingAltmanError {
    #[error("enzyme state count must be between 1 and 64 (received {0})")]
    StateCount(usize),
    #[error("transition {index} has an endpoint outside the enzyme state set")]
    TransitionEndpoint { index: usize },
    #[error("transition {index} requires a real nonnegative rate")]
    InvalidRate { index: usize },
    #[error("total enzyme must be real and nonnegative")]
    InvalidTotalEnzyme,
    #[error("no stationary state of unique normalized weight exists (tree sum is zero)")]
    ZeroNormalizer,
    #[error("King–Altman enumeration reached its work limit of {limit} steps")]
    WorkLimit { limit: usize },
    #[error("expected {expected} signed yields, received {actual}")]
    YieldCount { expected: usize, actual: usize },
    #[error(transparent)]
    Expression(#[from] ExprError),
}

impl KingAltman {
    /// Derives the normalized steady state by summing arborescences directed
    /// **into** each root. State indices are `0..state_count`; parallel edges
    /// are distinct and self-transitions affect flux but not the state balance.
    ///
    /// The output expressions are guarded by real nonnegative rates and a
    /// nonzero tree sum, the condition for a unique stationary probability
    /// on a finite nonnegative-rate graph. `max_steps` bounds transitions
    /// inspected and recursive enumeration steps in total. The state limit is 64.
    pub fn derive(
        state_count: usize,
        transitions: &[Transition],
        max_steps: usize,
    ) -> Result<Self, KingAltmanError> {
        if !(1..=64).contains(&state_count) {
            return Err(KingAltmanError::StateCount(state_count));
        }
        let mut budget = Budget {
            remaining: max_steps,
            limit: max_steps,
        };
        let mut outgoing = vec![Vec::new(); state_count];
        let mut conditions = Vec::new();
        for (index, edge) in transitions.iter().enumerate() {
            budget.step()?;
            if edge.from >= state_count || edge.to >= state_count {
                return Err(KingAltmanError::TransitionEndpoint { index });
            }
            let rate = ScalarDomain::Nonnegative
                .restrict(&edge.rate)
                .ok_or(KingAltmanError::InvalidRate { index })?;
            conditions.extend(rate.domain_conditions().iter().cloned());
            if edge.from != edge.to && !edge.rate.is_zero() {
                outgoing[edge.from].push(edge);
            }
        }
        let weights = (0..state_count)
            .map(|root| {
                tree_sum(
                    root,
                    0,
                    &outgoing,
                    &mut vec![None; state_count],
                    &mut budget,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        let normalizer = Expr::add(weights.iter().cloned());
        if normalizer.is_zero() {
            return Err(KingAltmanError::ZeroNormalizer);
        }
        conditions.extend(normalizer.domain_conditions().iter().cloned());
        let inverse_normalizer =
            Expr::pow(normalizer.without_conditions(), -1)?.with_conditions(conditions);
        let transition_weights = transitions
            .iter()
            .map(|edge| Expr::mul([edge.rate.clone(), weights[edge.from].clone()]))
            .collect();
        Ok(Self {
            weights,
            inverse_normalizer,
            transition_weights,
        })
    }

    /// Returns unnormalized weights in state order; these are tree sums, not
    /// probabilities.
    pub fn tree_weights(&self) -> &[Expr] {
        &self.weights
    }

    /// Returns stationary occupancy fractions in state order.
    pub fn fractions(&self) -> impl ExactSizeIterator<Item = Expr> + '_ {
        self.weights
            .iter()
            .map(|weight| Expr::mul([weight.clone(), self.inverse_normalizer.clone()]))
    }

    /// Derives a net production rate. Each signed yield specifies the product
    /// change per firing of the corresponding input transition.
    pub fn rate_law(&self, total_enzyme: Expr, yields: &[i32]) -> Result<Expr, KingAltmanError> {
        let total_enzyme = ScalarDomain::Nonnegative
            .restrict(&total_enzyme)
            .ok_or(KingAltmanError::InvalidTotalEnzyme)?;
        if yields.len() != self.transition_weights.len() {
            return Err(KingAltmanError::YieldCount {
                expected: self.transition_weights.len(),
                actual: yields.len(),
            });
        }
        let numerator = Expr::add(
            self.transition_weights
                .iter()
                .zip(yields)
                .filter(|&(_, &yield_)| yield_ != 0)
                .map(|(weight, &yield_)| Expr::mul([Expr::integer(yield_), weight.clone()])),
        );
        Ok(Expr::mul([
            total_enzyme,
            numerator,
            self.inverse_normalizer.clone(),
        ]))
    }
}

fn tree_sum(
    root: usize,
    from: usize,
    outgoing: &[Vec<&Transition>],
    successor: &mut [Option<usize>],
    budget: &mut Budget,
) -> Result<Expr, KingAltmanError> {
    budget.step()?;
    if from == outgoing.len() {
        return Ok(Expr::integer(1));
    }
    if from == root {
        return tree_sum(root, from + 1, outgoing, successor, budget);
    }
    let mut terms = Vec::new();
    for edge in &outgoing[from] {
        budget.step()?;
        if reaches(edge.to, from, successor) {
            continue;
        }
        successor[from] = Some(edge.to);
        let tails = tree_sum(root, from + 1, outgoing, successor, budget)?;
        successor[from] = None;
        terms.push(Expr::mul([edge.rate.clone(), tails]));
    }
    Ok(Expr::add(terms))
}

fn reaches(mut state: usize, target: usize, successor: &[Option<usize>]) -> bool {
    while state != target {
        let Some(next) = successor[state] else {
            return false;
        };
        state = next;
    }
    true
}

struct Budget {
    remaining: usize,
    limit: usize,
}

impl Budget {
    fn step(&mut self) -> Result<(), KingAltmanError> {
        self.remaining = self
            .remaining
            .checked_sub(1)
            .ok_or(KingAltmanError::WorkLimit { limit: self.limit })?;
        Ok(())
    }
}

#[cfg(test)]
mod tests;
