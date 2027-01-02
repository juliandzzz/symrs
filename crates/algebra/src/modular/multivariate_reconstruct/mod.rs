//! Vector-valued black-box reconstruction over Q(x₁, …, xₙ).
//!
//! Two independent univariate specializations reveal common factors before
//! the Cuyt–Lee shift. On each homogeneous slice, Zippel separates prefixes
//! and races dense Newton against sparse Ben-Or–Tiwari on shared probes.
//! Subtracting translated higher terms avoids expanding the shifted answer.
//!
//! The black-box checks are probabilistic (deterministically seeded for replay),
//! not a proof of equality. Callers with an exact identity can certify it instead.
//!
//! For sparse outputs with application-defined keys, use [`SparsePrimeReconstructor`]
//! per field and share a [`SupportPlan`] across fields. The dense coordinator
//! [`RationalReconstructState`] also handles prime selection and CRT lifting.

mod factors;
mod grid;
mod lift;
mod prime;
mod race;
mod rays;
mod sparse;
#[cfg(test)]
mod sparse_tests;
#[cfg(test)]
mod tests;

pub use sparse::{PrimeFunction, SparseError, SparsePrimeReconstructor, SparseProbe, SupportPlan};

use std::ops::ControlFlow;

use rayon::prelude::*;

use super::{Zp64, large_prime_fields};
use crate::{RationalFunction, Symbol};
use lift::{CrtRationalLifter, PrimeRationalImage};
use prime::PrimeReconstructState;

/// Work bounds. All trial fields, including fresh verification fields, count
/// against `max_primes`. Singular probes count against the sample budget.
/// By default the search is unbounded. For potentially invalid or entirely
/// singular oracles, set both a field budget and a per-field probe budget
/// or use a cooperative cancellation scope.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BlackBoxReconstructLimits {
    /// Maximum sum of numerator and denominator total degrees per output.
    pub max_total_degree: u32,
    /// Maximum number of distinct prime fields.
    pub max_primes: usize,
    /// Maximum number of oracle calls in any field.
    pub max_samples_per_prime: usize,
    /// Maximum singular probes before discarding a field, across all stages.
    pub max_singular_samples_per_prime: usize,
    /// Independent points per image and fresh fields for a stable lift (at least one).
    pub verification_probes: usize,
    /// Maximum supported monomials per numerator or denominator.
    pub max_terms: usize,
}

impl Default for BlackBoxReconstructLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

impl BlackBoxReconstructLimits {
    /// Removes all work ceilings. Verification is a required sample count,
    /// not a ceiling; keep the usual two independent checks.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self::new(usize::MAX, u32::MAX)
            .with_max_samples_per_prime(usize::MAX)
            .with_max_singular_samples_per_prime(usize::MAX)
            .with_max_terms(usize::MAX)
    }

    /// Explicitly bounded search (including finite point, singular and support budgets).
    #[must_use]
    pub const fn new(max_primes: usize, max_total_degree: u32) -> Self {
        Self {
            max_total_degree,
            max_primes,
            max_samples_per_prime: 4_194_304,
            max_singular_samples_per_prime: 4_096,
            verification_probes: 2,
            max_terms: 262_144,
        }
    }

    #[must_use]
    pub const fn with_max_total_degree(mut self, value: u32) -> Self {
        self.max_total_degree = value;
        self
    }

    #[must_use]
    pub const fn with_max_primes(mut self, value: usize) -> Self {
        self.max_primes = value;
        self
    }

    #[must_use]
    pub const fn with_max_samples_per_prime(mut self, value: usize) -> Self {
        self.max_samples_per_prime = value;
        self
    }

    #[must_use]
    pub const fn with_max_singular_samples_per_prime(mut self, value: usize) -> Self {
        self.max_singular_samples_per_prime = value;
        self
    }

    #[must_use]
    pub const fn with_verification_probes(mut self, value: usize) -> Self {
        self.verification_probes = value;
        self
    }

    #[must_use]
    pub const fn with_max_terms(mut self, value: usize) -> Self {
        self.max_terms = value;
        self
    }
}

/// A transport unit: send `field.characteristic()` and the points in order.
/// Each point uses the caller's variable order. Return one vector of canonical
/// residues per point in the same order, or `None` at poles or unlucky points.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PrimeProbeBatch {
    pub field: Zp64,
    pub points: Vec<Vec<u64>>,
}

type Responses = Vec<Option<Vec<u64>>>;

/// Reconstructs all outputs from the same probes. Large batches run on Rayon.
/// Returns `Ok(None)` for cancellation, exhausted limits, duplicate variables or malformed
/// responses; the oracle's own errors are propagated unchanged.
pub fn reconstruct_rational_black_box<E: Send>(
    variables: &[Symbol],
    num_outputs: usize,
    limits: BlackBoxReconstructLimits,
    evaluate: impl Fn(Zp64, &[u64]) -> Result<Option<Vec<u64>>, E> + Sync,
) -> Result<Option<Vec<RationalFunction>>, E> {
    reconstruct_rational_with_batches(variables, num_outputs, limits, |batch| {
        batch.evaluate(|point| evaluate(batch.field, point))
    })
}

/// Synchronous coordinator for an ordered local or distributed batch evaluator.
/// No executor or transport is required on the coordinator.
/// Cancellation returns `Ok(None)`; `Err` is reserved for evaluator failures.
pub fn reconstruct_rational_with_batches<E>(
    variables: &[Symbol],
    num_outputs: usize,
    limits: BlackBoxReconstructLimits,
    mut evaluate: impl FnMut(&PrimeProbeBatch) -> Result<Responses, E>,
) -> Result<Option<Vec<RationalFunction>>, E> {
    let mut state = RationalReconstructState::new(variables, num_outputs, limits);
    while let Some(batch) = state.next_batch() {
        let values = evaluate(batch)?;
        if !state.submit(values) {
            return Ok(None);
        }
    }
    Ok(state.into_result())
}

/// Resumable coordinator. Poll [`Self::next_batch`], evaluate the points
/// externally, then [`Self::submit`] the ordered responses. Repeated polls
/// before submission return the same batch, including after a transport error.
pub struct RationalReconstructState {
    variables: Vec<Symbol>,
    outputs: usize,
    limits: BlackBoxReconstructLimits,
    fields: Box<dyn Iterator<Item = Zp64> + Send + Sync>,
    lift: CrtRationalLifter,
    pending: Option<PrimeReconstructState>,
    checking: Option<(Vec<RationalFunction>, usize)>,
    result: Option<Vec<RationalFunction>>,
}

impl RationalReconstructState {
    /// Starts a reconstruction with the deterministic large-prime stream.
    pub fn new(
        variables: &[Symbol],
        num_outputs: usize,
        limits: BlackBoxReconstructLimits,
    ) -> Self {
        let mut state = Self {
            variables: variables.to_vec(),
            outputs: num_outputs,
            limits,
            fields: Box::new(large_prime_fields(limits.max_primes)),
            lift: CrtRationalLifter::default(),
            pending: None,
            checking: None,
            result: None,
        };
        let mut symbols = variables.to_vec();
        symbols.sort_unstable();
        symbols.dedup();
        if num_outputs == 0 {
            state.result = Some(Vec::new());
        } else if symbols.len() == variables.len()
            && limits.max_samples_per_prime > 0
            && limits.max_terms > 0
        {
            state.start_field();
        }
        state
    }

    /// `None` means convergence, exhaustion or cancellation. See [`Self::into_result`].
    pub fn next_batch(&self) -> Option<&PrimeProbeBatch> {
        symrs_core::check_cancelled().ok()?;
        self.pending.as_ref().map(PrimeReconstructState::batch)
    }

    /// Rejects invalid dimensions or noncanonical residues without consuming
    /// the request. Returns `false` also if no request is outstanding.
    pub fn submit(&mut self, values: Responses) -> bool {
        if symrs_core::check_cancelled().is_err() {
            return false;
        }
        let Some(prime) = self.pending.as_mut() else {
            return false;
        };
        if !prime.valid_responses(&values, self.outputs) {
            return false;
        }
        let image = match prime.accept(values) {
            Some(ControlFlow::Continue(())) => return true,
            Some(ControlFlow::Break(image)) => Some(image),
            None => None,
        };
        self.pending = None;
        if let Some(image) = image {
            if let Some((candidate, remaining)) = self.checking.take() {
                if remaining == 1 {
                    self.result = Some(candidate);
                    return true;
                }
                self.checking = Some((candidate, remaining - 1));
            } else if let Some(candidate) = self.lift.push(image, &self.variables, true) {
                self.checking = Some((candidate, self.limits.verification_probes.max(1)));
            }
        } else {
            self.checking = None;
        }
        self.start_field();
        true
    }

    /// Extracts the independently checked result, or `None` if not converged.
    pub fn into_result(self) -> Option<Vec<RationalFunction>> {
        self.result
    }

    fn start_field(&mut self) {
        for field in &mut self.fields {
            if symrs_core::check_cancelled().is_err() {
                break;
            }
            let arity = self.variables.len();
            if let Some((candidate, _)) = &self.checking {
                let Some(image) = PrimeRationalImage::project(field, &self.variables, candidate)
                else {
                    continue;
                };
                self.pending = PrimeReconstructState::verify(field, arity, self.limits, image);
            } else {
                self.pending = PrimeReconstructState::new(
                    field,
                    arity,
                    self.limits,
                    self.lift.likely_support(),
                );
            }
            break;
        }
    }
}

impl PrimeProbeBatch {
    pub(crate) fn evaluate<E: Send>(
        &self,
        evaluate: impl Fn(&[u64]) -> Result<Option<Vec<u64>>, E> + Sync,
    ) -> Result<Responses, E> {
        let probe = |point: &Vec<u64>| {
            if symrs_core::check_cancelled().is_err() {
                return Ok(None);
            }
            evaluate(point)
        };
        if self.points.len() >= 16 && rayon::current_num_threads() > 1 {
            let active = symrs_core::ActiveCancellation::snapshot();
            self.points
                .par_iter()
                .map(|point| active.enter(|| probe(point)))
                .collect()
        } else {
            self.points.iter().map(probe).collect()
        }
    }
}

/// The exact solver replaces stabilization and fresh-field checks by a proof,
/// so even a supplied pool containing one small prime can suffice.
pub(crate) fn reconstruct_certified<P: Sync>(
    variables: &[Symbol],
    limits: BlackBoxReconstructLimits,
    fields: impl Iterator<Item = Zp64>,
    prepare: impl Fn(Zp64) -> Option<P>,
    evaluate: impl Fn(&P, &[u64]) -> Option<Vec<u64>> + Sync,
    certify: impl Fn(&[RationalFunction]) -> bool,
) -> Option<Vec<RationalFunction>> {
    let mut lift = CrtRationalLifter::default();
    for field in fields.take(limits.max_primes) {
        symrs_core::check_cancelled().ok()?;
        let Some(projected) = prepare(field) else {
            continue;
        };
        let prime =
            PrimeReconstructState::new(field, variables.len(), limits, lift.likely_support())?;
        if let Some(image) = prime.evaluate(|point| evaluate(&projected, point))
            && let Some(candidate) = lift.push(image, variables, false)
            && certify(&candidate)
        {
            return Some(candidate);
        }
    }
    None
}
