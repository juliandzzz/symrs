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
//! Real univariate connections with fixed rational poles can also be reduced
//! to ε-form using Moser–Lee balances and solved order by order in hyperlogarithms.
//! Graphs outside the hyperlogarithmic route can be continued via IBP in multiprecision.

pub mod amflow;
pub mod bridge;
pub mod cache;
mod canonical;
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

use crate::ibp::{IbpCacheError, IntegralId, ReductionError};

pub use bridge::{GraphFlowError, MpFeynmanFlow, MpFlowSettings};

pub use cache::{BoundaryCache, BoundarySeed, CacheError};
pub use canonical::{CanonicalError, CanonicalSystem};
pub use de_system::DifferentialEquationSystem;
pub use frobenius::{LogBranch, LogFrobeniusSeed};
pub use mp::{MpIntegralEvaluator, MpLogFrobeniusSeed, MpTransportedValues};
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
    #[error("numerical flow failed: {0}")]
    Numerical(String),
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
