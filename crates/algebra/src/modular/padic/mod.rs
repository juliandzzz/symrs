//! Reconstruct a Laurent expansion with rational functions of the remaining
//! variables as coefficients (arXiv:2506.08452, §§3–5). Each prime/point
//! supplies all orders. After lifting a coefficient over Q, subtract its
//! entire p-adic value before reading the next digit, including all carries.

mod arithmetic;
mod probes;

use std::collections::TryReserveError;
use std::ops::Range;

use symrs_core::{check_cancelled, check_cancelled_now};

pub use arithmetic::{PadicRing, PadicSample};
use probes::{Coefficient, ProbeCache, Projection};

use super::BlackBoxEvalError;
use crate::rational_function::{exact_quotient, polynomial_gcd};
use crate::{
    BlackBoxReconstructLimits, Polynomial, RationalFunction, RationalFunctionError,
    RationalReconstructState, Symbol,
};

/// Errors distinct from inconclusive interpolation or a failed holdout.
#[derive(Debug, thiserror::Error)]
pub enum LaurentError {
    #[error("invalid or unrepresentable Laurent order range")]
    InvalidOrders,
    #[error(transparent)]
    Evaluation(#[from] BlackBoxEvalError),
    #[error(transparent)]
    Arithmetic(#[from] RationalFunctionError),
    #[error(transparent)]
    Allocation(#[from] TryReserveError),
}

impl From<symrs_core::Cancelled> for LaurentError {
    fn from(error: symrs_core::Cancelled) -> Self {
        Self::Evaluation(error.into())
    }
}

/// Reconstruct `f(x, λ) = Σ b_i(x) λ^i` for the half-open range `orders`.
/// Its start must be a lower bound on the valuation. For example, for
/// `1 / (λ² (x + λ))` and `-2..3`, return
/// `ring.sample(-2, &1.into(), &(BigInt::from(point[0]) + ring.prime()))`.
/// The result starts with `b_{-2}` and includes any zero coefficients.
///
/// The oracle receives canonical integer lifts in caller variable order and
/// may run concurrently. Return `Pole` or `Singularity` at bad points.
/// Degree and term bounds apply to each denominator-cleared interpolation;
/// distinct prime/point calls are also bounded across orders. Prime budgets
/// include a final `verification_probes` (at least one) fresh primes for
/// checking the whole series. Pass `BlackBoxReconstructLimits::unbounded()`
/// for no work ceilings. Checks are probabilistic, deterministically seeded.
/// `Ok(None)` means inconclusive reconstruction, not a partial expansion.
pub fn reconstruct_laurent(
    variables: &[Symbol],
    orders: Range<i64>,
    limits: BlackBoxReconstructLimits,
    evaluate: impl Fn(&PadicRing, &[u64]) -> Result<PadicSample, BlackBoxEvalError> + Sync,
) -> Result<Option<Vec<RationalFunction>>, LaurentError> {
    check_cancelled_now()?;
    if orders.start > orders.end {
        return Err(LaurentError::InvalidOrders);
    }
    let digits = usize::try_from(orders.start.abs_diff(orders.end))
        .map_err(|_| LaurentError::InvalidOrders)?;
    let mut result = Vec::new();
    let mut images = Vec::new();
    result.try_reserve_exact(digits)?;
    images.try_reserve_exact(digits)?;
    let mut probes = ProbeCache::new(orders.start, digits, &evaluate);
    for _ in orders {
        check_cancelled()?;
        let mask = Projection::new(variables, &predict_denominator(&result)?);
        let mut state = RationalReconstructState::new(variables, 1, limits);
        while let Some(batch) = state.next_batch() {
            let Some(rows) =
                probes.evaluate(batch, &images, &mask, limits.max_samples_per_prime)?
            else {
                return Ok(None);
            };
            if !state.submit(rows) {
                check_cancelled_now()?;
                return Ok(None);
            }
        }
        check_cancelled_now()?;
        let Some(scaled) = state.into_result().and_then(|mut values| values.pop()) else {
            return Ok(None);
        };
        let coefficient = mask.restore(scaled)?;
        images.push(Coefficient::new(variables, &coefficient));
        result.push(coefficient);
    }
    if !images.is_empty() && !probes.verify(variables.len(), &images, limits)? {
        return Ok(None);
    }
    check_cancelled_now()?;
    Ok(Some(result))
}

// Reuse the last denominator, extrapolating only the multiplicities that
// increased. For D_i = F G^(i+1), D_i / gcd(D_i,D_{i-1}) = G. Unlike a
// factorization/lookahead this needs no additional probes. Any new factors
// remain in the rational interpolation; overpredictions cancel on restore.
fn predict_denominator(known: &[RationalFunction]) -> Result<Polynomial, RationalFunctionError> {
    let Some((last, earlier)) = known.split_last() else {
        return Ok(Polynomial::one());
    };
    let denominator = last.denominator();
    let Some(previous) = earlier.last() else {
        return Ok(denominator.clone());
    };
    if denominator.variables().is_empty() || previous.denominator() == denominator {
        return Ok(denominator.clone());
    }
    let fixed = polynomial_gcd(denominator, previous.denominator())?;
    let growth = exact_quotient(denominator, &fixed)?;
    Ok(denominator.mul(&growth)?)
}

#[cfg(test)]
mod tests;
