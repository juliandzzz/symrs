//! Stateless modular evaluation shared by reconstruction and elimination clients.

use super::Zp64;
use super::multivariate_reconstruct::{BlackBoxReconstructLimits, reconstruct_rational_black_box};
use crate::{RationalFunction, Symbol};
use symrs_core::{Cancelled, check_cancelled, check_cancelled_now};

/// Evaluate one point, without depending on probe order, field or thread history.
/// Inputs are canonical residues. On success every slot of `out` must be
/// overwritten with a canonical residue; failed outputs are discarded.
/// Implementations must support simultaneous calls, including at different primes.
pub trait ModularBlackBox: Send + Sync {
    fn eval(&self, prime: Zp64, point: &[u64], out: &mut [u64]) -> Result<(), BlackBoxEvalError>;
}

/// Only `Pole` and `Singularity` are recoverable by drawing another probe.
#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum BlackBoxEvalError {
    #[error("singular modular image")]
    Singularity,
    #[error("pole at the evaluation point")]
    Pole,
    #[error("invalid modular output size or residue")]
    InvalidOutput,
    #[error(transparent)]
    Cancelled(#[from] Cancelled),
}

impl<F> ModularBlackBox for F
where
    F: Fn(Zp64, &[u64], &mut [u64]) -> Result<(), BlackBoxEvalError> + Send + Sync,
{
    fn eval(&self, prime: Zp64, point: &[u64], out: &mut [u64]) -> Result<(), BlackBoxEvalError> {
        self(prime, point, out)
    }
}

/// Reconstruct vector outputs over Q and check the lift on fresh prime fields.
/// `Ok(None)` means the coordinator could not reconstruct within the requested
/// bounds. Unlike the callback-based coordinator, cancellation is an error.
/// For oracles that may be singular everywhere, specify finite prime and
/// per-prime probe limits or arrange cancellation of the unbounded search.
pub fn reconstruct_modular(
    variables: &[Symbol],
    num_outputs: usize,
    limits: BlackBoxReconstructLimits,
    oracle: &(impl ModularBlackBox + ?Sized),
) -> Result<Option<Vec<RationalFunction>>, BlackBoxEvalError> {
    check_cancelled_now()?;
    let candidate =
        reconstruct_rational_black_box(variables, num_outputs, limits, |prime, point| {
            check_cancelled()?;
            let mut out = Vec::new();
            out.try_reserve_exact(num_outputs)
                .map_err(|_| BlackBoxEvalError::InvalidOutput)?;
            // The characteristic is never canonical, even at the largest word prime.
            out.resize(num_outputs, prime.characteristic());
            match oracle.eval(prime, point, &mut out) {
                Err(BlackBoxEvalError::Pole | BlackBoxEvalError::Singularity) => Ok(None),
                Err(error) => Err(error),
                Ok(()) if out.iter().any(|&value| value >= prime.characteristic()) => {
                    Err(BlackBoxEvalError::InvalidOutput)
                }
                Ok(()) => Ok(Some(out)),
            }
        })?;
    check_cancelled_now()?;
    Ok(candidate)
}

#[cfg(test)]
mod tests {
    use super::*;
    use symrs_core::{CancellationToken, with_cancellation};

    #[test]
    fn skips_bad_fields_and_certifies_each_output_on_new_primes() {
        let limits = BlackBoxReconstructLimits::new(10, 64)
            .with_max_singular_samples_per_prime(0)
            .with_verification_probes(2);
        let primes = crate::large_primes(10).collect::<Vec<_>>();
        let oracle = |f: Zp64, x: &[u64], out: &mut [u64]| {
            if f.characteristic() == primes[0] {
                return Err(BlackBoxEvalError::Pole);
            }
            if f.characteristic() == primes[1] {
                return Err(BlackBoxEvalError::Singularity);
            }
            out[0] = x[0];
            out[1] = f.pow(x[0], 24);
            Ok(())
        };
        let x = Symbol::new("x");
        let dynamic: &dyn ModularBlackBox = &oracle;
        let values = reconstruct_modular(std::slice::from_ref(&x), 2, limits, dynamic)
            .unwrap()
            .unwrap();
        let x = RationalFunction::variable(x);
        assert_eq!(values, [x.clone(), x.pow(24).unwrap()]);
        // A per-field constant has no rational lift agreeing on fresh fields.
        let changed = |f: Zp64, _: &[u64], out: &mut [u64]| {
            out[0] = 1;
            out[1] = if primes[..2].contains(&f.characteristic()) {
                2
            } else {
                3
            };
            Ok(())
        };
        assert_eq!(
            reconstruct_modular(&[], 2, limits.with_max_primes(4), &changed),
            Ok(None)
        );
    }

    #[test]
    fn malformed_success_and_both_cancellation_sources_are_fatal() {
        let limits = BlackBoxReconstructLimits::unbounded();
        let run = |oracle: &dyn ModularBlackBox| reconstruct_modular(&[], 1, limits, oracle);
        assert_eq!(
            run(&|_: Zp64, _: &[u64], _: &mut [u64]| Ok(())),
            Err(BlackBoxEvalError::InvalidOutput)
        );
        let reason = BlackBoxEvalError::Cancelled(Cancelled::timeout());
        assert_eq!(
            run(&|_: Zp64, _: &[u64], _: &mut [u64]| Err(reason)),
            Err(reason)
        );
        let token = CancellationToken::new();
        let result = with_cancellation(&token, || {
            run(&|_: Zp64, _: &[u64], _: &mut [u64]| {
                token.cancel();
                Err(BlackBoxEvalError::Pole)
            })
        });
        assert_eq!(
            result,
            Err(BlackBoxEvalError::Cancelled(Cancelled::requested()))
        );
    }

    #[test]
    fn a_learned_elimination_is_a_vector_oracle_across_fields_and_poles() {
        use crate::modular::trace_vm::{EliminationTrace, TraceError};

        // (x+y) I_j = x I_{j+1}, ending at one free master.
        let n = 24;
        let rows = |f: Zp64, x, y| {
            (0..n)
                .map(|j| vec![(j, f.add(x, y)), (j + 1, f.neg(x))])
                .collect::<Vec<_>>()
        };
        let seed = Zp64::new(101).unwrap();
        let trace = EliminationTrace::record(seed, n + 1, &rows(seed, 2, 3), &[0, n / 2]).unwrap();
        let oracle = |f: Zp64, point: &[u64], out: &mut [u64]| {
            let coefficients = trace
                .replay(f, &rows(f, point[0], point[1]))
                .map_err(|error| match error {
                    TraceError::ZeroPivot { .. } => BlackBoxEvalError::Singularity,
                    TraceError::Cancelled(e) => e.into(),
                    _ => BlackBoxEvalError::InvalidOutput,
                })?;
            for (slot, row) in out.iter_mut().zip(coefficients) {
                *slot = row.first().map_or(0, |entry| entry.1);
            }
            Ok(())
        };
        assert_eq!(
            oracle.eval(seed, &[1, 100], &mut [0; 2]),
            Err(BlackBoxEvalError::Singularity)
        );
        let variables = [Symbol::new("x"), Symbol::new("y")];
        let result = reconstruct_modular(
            &variables,
            2,
            BlackBoxReconstructLimits::new(12, 48),
            &oracle,
        )
        .unwrap()
        .unwrap();
        let [x, y] = variables.map(RationalFunction::variable);
        let quotient = x.div(&x.add(&y).unwrap()).unwrap();
        assert_eq!(
            result,
            [quotient.pow(24).unwrap(), quotient.pow(12).unwrap()]
        );
    }
}
