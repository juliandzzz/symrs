//! Differential-equation transport of dimensionally regulated integrals.
//!
//! Connections are exact rational functions and use `d = 4 - 2*epsilon`.
//! Continue in one variable or pull a multi-parameter Pfaffian connection back
//! along a path. Numerical continuation uses either binary64 or caller-selected
//! multiprecision Taylor and logarithmic Frobenius series.
//!
//! The transport follows the local-series strategy of Hidding’s DiffExp;
//! auxiliary boundary data follow the mass-flow strategy of Liu and Ma’s
//! AMFlow. Change to a regulator-regular master basis before ε-expanded transport.
//! Real connections with regulator-independent poles rational in the spectator
//! parameters can also be reduced to ε-form using Moser–Lee balances and solved
//! order by order in hyperlogarithms.
//! Graphs outside the hyperlogarithmic route can be continued via IBP in multiprecision.

pub mod amflow;
pub mod bridge;
pub mod cache;
mod canonical;
mod certified;
mod connection;
pub mod de_system;
pub mod elliptic;
mod frobenius;
pub mod mp;
pub mod multiparam;
mod poles;
mod series;
pub mod transport;

use symrs_algebra::RationalFunctionError;
use thiserror::Error;

use crate::ibp::batch::BatchPool;
use crate::ibp::{IbpCacheError, IntegralId, ReductionError};

pub use bridge::{GraphFlowError, MpFeynmanFlow, MpFlowSettings};

pub use cache::{BoundaryCache, BoundarySeed, CacheError};
pub use canonical::{CanonicalError, CanonicalSystem};
pub use de_system::DifferentialEquationSystem;
pub use frobenius::{LogBranch, LogFrobeniusSeed};
pub use mp::{MpIntegralEvaluator, MpLogFrobeniusSeed, MpMatrixJet, MpTransportedValues};
pub use multiparam::{
    ComplexRational, MultiParameterDifferentialEquation, ParameterPath, PathSegment,
};
pub use series::{Complex64, LaurentSeries, MpBoundarySeed, MpLaurentSeries};
pub use transport::{
    EvaluationOptions, IntegralEvaluator, ThresholdPrescription, TransportedValues,
};

/// An error in construction or numerical continuation of a flow.
#[derive(Debug, Error)]
pub enum FlowError {
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error("{0}")]
    InvalidInput(String),
    #[error("IBP reduction requires a master outside the supplied basis: {0}")]
    MissingMaster(IntegralId),
    #[error(transparent)]
    Reduction(#[from] ReductionError),
    #[error(transparent)]
    IbpCache(#[from] IbpCacheError),
    #[error(transparent)]
    Rational(#[from] RationalFunctionError),
    #[error(transparent)]
    Period(#[from] elliptic::EllipticError),
    #[error(transparent)]
    Ore(#[from] symrs::math::OreError),
    #[error(transparent)]
    Gaussian(#[from] symrs_algebra::GaussianRationalError),
    #[error(transparent)]
    CyclicRelation(#[from] symrs_algebra::linear::exact_field::FieldError<RationalFunctionError>),
    #[error("numerical flow failed: {0}")]
    Numerical(String),
    #[error(transparent)]
    Ball(#[from] symrs_algebra::ball::Error),
    #[error(transparent)]
    HighPrecision(#[from] symrs_algebra::high_precision::HighPrecisionError),
    #[error(
        "non-integrable flow for parameters {first:?}, {second:?} at matrix entry [{row}][{column}]"
    )]
    NonIntegrable {
        first: symrs_core::Symbol,
        second: symrs_core::Symbol,
        row: usize,
        column: usize,
    },
}

fn evaluate_batch<T: Sync, U: Send>(
    pool: &BatchPool,
    inputs: &[T],
    threshold: usize,
    evaluate: impl Fn(&T) -> Result<U, FlowError> + Sync,
) -> Result<Vec<U>, FlowError> {
    symrs_core::check_cancelled()?;
    if inputs.len() < threshold || pool.workers() == 1 {
        return inputs.iter().map(evaluate).collect();
    }
    pool.map(inputs, evaluate)
        .map_err(|error| {
            FlowError::InvalidInput(format!("cannot build flow worker pool: {error}"))
        })?
        .into_iter()
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    use symrs_algebra::RationalFunction;
    use symrs_algebra::high_precision::{BinaryPrecision, HighPrecisionComplex};
    use symrs_core::{CancellationToken, Cancelled, Symbol, with_cancellation, with_timeout};

    fn scalar_system(entry: RationalFunction) -> DifferentialEquationSystem {
        DifferentialEquationSystem::from_matrix(
            Symbol::new("x"),
            Symbol::new("eps"),
            vec![vec![entry]],
        )
        .unwrap()
    }

    #[test]
    fn transport_accepts_wide_laurent_windows_and_large_local_orders() -> Result<(), FlowError> {
        let system = scalar_system(RationalFunction::zero());
        let options = EvaluationOptions {
            series_order: 8,
            epsilon_order: 64,
            ..EvaluationOptions::default()
        };
        let seed = LaurentSeries::new(0, vec![Complex64::ONE; 65])?;
        let boundary = BoundarySeed::new(Complex64::ZERO, vec![seed]);
        for options in [
            options,
            EvaluationOptions {
                series_order: 257,
                epsilon_order: 0,
                ..options
            },
        ] {
            let evaluator = IntegralEvaluator::new(&system, options)?;
            let (values, _) = evaluator.evaluate(&boundary, Complex64::ONE)?;
            assert_eq!(values[0].max_power(), options.epsilon_order);
            assert_eq!(values[0].coefficient(options.epsilon_order), Complex64::ONE);
        }
        let p = BinaryPrecision::new(64)?;
        let seed = MpLaurentSeries::new(0, vec![HighPrecisionComplex::one(p)])?;
        let boundary = MpBoundarySeed::new(HighPrecisionComplex::zero(p), vec![seed])?;
        let evaluator = MpIntegralEvaluator::new(
            &system,
            p,
            EvaluationOptions {
                series_order: 2049,
                epsilon_order: 0,
                ..options
            },
        )?;
        let (values, _) = evaluator.evaluate(&boundary, &HighPrecisionComplex::one(p))?;
        assert_eq!(values, boundary.values());
        assert!(matches!(
            IntegralEvaluator::new(
                &system,
                EvaluationOptions {
                    series_order: usize::MAX,
                    ..options
                }
            ),
            Err(FlowError::InvalidInput(_))
        ));
        Ok(())
    }

    #[test]
    fn sparse_connection_keeps_high_powers_outside_the_requested_window() -> Result<(), FlowError> {
        let x = RationalFunction::variable(Symbol::new("x"));
        let eps = RationalFunction::variable(Symbol::new("eps"));
        let entry = RationalFunction::one().add(&x.pow(4097)?.mul(&eps.pow(1025)?)?)?;
        let system = scalar_system(entry);
        let boundary = BoundarySeed::new(
            Complex64::ZERO,
            vec![LaurentSeries::new(0, vec![Complex64::ONE])?],
        );
        let evaluator = IntegralEvaluator::new(
            &system,
            EvaluationOptions {
                epsilon_order: 0,
                ..EvaluationOptions::default()
            },
        )?;
        let (values, _) = evaluator.evaluate(&boundary, Complex64::ONE)?;
        assert!((values[0].coefficient(0).re - std::f64::consts::E).abs() < 1e-12);
        Ok(())
    }

    #[test]
    fn large_vacuum_powers_do_not_overflow_the_normalization() -> Result<(), FlowError> {
        let seed = amflow::tadpole_seed(Complex64::ONE, 65_538, 0)?;
        assert_eq!(seed.coefficient(0).re, 1.0 / (65_537.0 * 65_536.0));
        let wide = amflow::tadpole_seed(Complex64::ONE, 2, 64)?;
        assert_eq!(wide.max_power(), 64);
        assert!(amflow::tadpole_seed(Complex64::ONE, 1, i32::MAX).is_err());
        Ok(())
    }

    #[test]
    fn cancellation_reaches_flow_workers_after_dispatch() {
        let token = CancellationToken::new();
        let result = with_cancellation(&token, || {
            evaluate_batch(&BatchPool::new(2), &[1, 2, 3, 4], 2, |&power| {
                token.cancel();
                amflow::tadpole_seed(Complex64::ONE, power, 0)
            })
        });
        assert!(matches!(result, Err(FlowError::Cancelled(e)) if e.is_requested()));
    }

    #[test]
    fn canonical_reduction_and_transport_report_timeout() {
        let system = scalar_system(RationalFunction::zero());
        let evaluator = IntegralEvaluator::new(&system, EvaluationOptions::default()).unwrap();
        let seed = LaurentSeries::new(0, vec![Complex64::ONE; 2]).unwrap();
        let boundary = BoundarySeed::new(Complex64::ZERO, vec![seed]);
        let timeout = std::time::Duration::ZERO;
        assert!(matches!(
            with_timeout(timeout, || system.canonicalize()),
            Err(CanonicalError::Cancelled(e)) if e == Cancelled::timeout()
        ));
        assert!(matches!(
            with_timeout(timeout, || evaluator.evaluate(&boundary, Complex64::ONE)),
            Err(FlowError::Cancelled(e)) if e.is_timeout()
        ));
    }

    #[test]
    fn tiny_batches_stay_on_the_caller_and_stop_at_the_first_error() {
        let pool = BatchPool::new(3);
        let caller = std::thread::current().id();
        for threshold in [2, 4] {
            for size in 0..threshold {
                let items = &[1, 2, 3][..size];
                let output = evaluate_batch(&pool, items, threshold, |&value| {
                    assert_eq!(std::thread::current().id(), caller);
                    Ok(value)
                })
                .unwrap();
                assert_eq!(output, items);
            }
        }
        let result = evaluate_batch(&pool, &[1, 2, 3], 4, |&value| {
            assert!(value < 3);
            if value == 2 {
                Err(FlowError::InvalidInput("second".into()))
            } else {
                Ok(value)
            }
        });
        assert!(matches!(result, Err(FlowError::InvalidInput(error)) if error == "second"));
    }
}
